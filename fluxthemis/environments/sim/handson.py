"""HandsOn ``handson-eval-v1`` evaluation adapter for FluxThemis."""

from __future__ import annotations

import fcntl
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from functools import cached_property
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np

from fluxthemis.engines.runners.evaluation import utc_now
from fluxthemis.engines.runners.resume import atomic_json
from fluxthemis.engines.utils import ENVIRONMENTS
from fluxthemis.environments.base import SingleEnvironmentAdapter
from fluxthemis.structures import (CaseRejection, EpisodeInterruption,
                                   StepResult, TaskSpec, positive_integer)

TRACK = 'multi_task'
DEV_RUN_SCHEMA = 'fluxthemis_handson_dev_v1'
TRANSPORT = 'http_physical_eef52'
NATIVE_RENDERS_PER_VIEW = 6
SUITES = ('all', 'core', 'transfer', 's1')
S1_TASKS: tuple[str, ...] = (
    't03_cover_box',
    't05_fill_cup',
    't09_insert_peg',
    't10_lift_carton',
    't14_move_and_click_mouse',
    't16_open_laptop',
    't21_pass_block',
    't24_place_ball_in_bowl',
    't32_press_soap_pump',
    't35_rotate_propeller',
)
VIEWS = ('front', 'wrist_left', 'wrist_right')
NATIVE_VIEWS = ('main', 'wrist_left', 'wrist_right')
_RENDERS_ENV = 'FLUXTHEMIS_HANDSON_RENDERS_PER_VIEW'
_RENDERER_GPU_ENV = 'FLUXTHEMIS_HANDSON_RENDERER_GPU'
_NATIVE_MODULE = 'handson.evaluation'


def check_suite_interfaces():
    """Load the HandsOn leaderboard and verify the evaluation protocol."""
    from handson.evaluation import leaderboard, suite

    required = ('manifest', 'public_seed', 'trial_dir', 'attempt_dirs',
                'attempt_complete', 'attempt_state', 'collect_row', 'score',
                'evaluator_identity', 'SKIPPED')
    if (getattr(leaderboard, 'PROTOCOL', None) != 'handson-eval-v1'
            or not all(hasattr(leaderboard, name) for name in required)
            or not hasattr(suite, '_prepare_run')):
        raise RuntimeError(
            'Incompatible HandsOn evaluation suite; install a '
            'compatible version with scripts/install_handson.sh')
    return leaderboard


def _bounded_count(value: int, name: str, maximum: int) -> int:
    if positive_integer(value, name) > maximum:
        raise ValueError(f'{name} must be at most {maximum}, got {value!r}')
    return value


def _eef52(value: Any) -> np.ndarray:
    vector = np.asarray(value)
    if (vector.shape != (52, ) or vector.dtype != np.float32
            or not np.isfinite(vector).all()):
        raise ValueError('Expected a finite float32 HandsOn EEF52 vector')
    return vector


@contextmanager
def _directory(name, parent_fd=None):
    """Pin a real directory without following a symbolic link at this entry."""
    fd = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        if parent_fd is not None and _mount_id(fd) != _mount_id(parent_fd):
            raise OSError(f'Unexpected HandsOn mount point at {name!r}')
        yield fd
    finally:
        os.close(fd)


def _mount_id(fd: int) -> str:
    # Linux mount IDs distinguish bind mounts on the same device as well.
    with open(f'/proc/self/fdinfo/{fd}') as info:
        for line in info:
            if line.startswith('mnt_id:'):
                return line.split()[1]
    raise OSError('Cannot identify the HandsOn output mount')


def _remove_cache_tree(parent_fd: int, name: str,
                       expected: os.stat_result) -> None:
    with _directory(name, parent_fd) as fd:
        if not os.path.samestat(os.fstat(fd), expected):
            raise OSError(f'HandsOn cache directory was replaced: {name!r}')
        with os.scandir(fd) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    _remove_cache_tree(fd, entry.name,
                                       entry.stat(follow_symlinks=False))
                else:
                    os.unlink(entry.name, dir_fd=fd)
        if not os.path.samestat(
                expected, os.stat(
                    name, dir_fd=parent_fd, follow_symlinks=False)):
            raise OSError(f'HandsOn cache directory was replaced: {name!r}')
        os.rmdir(name, dir_fd=parent_fd)


@dataclass
class _TrialBridge:
    """Thread-safe handoff between one native trial and ``reset``/``step``."""

    task_id: str
    episode_index: int
    candidate: int
    seed: int
    attempt: Path
    attempt_fd: int
    can_retry: bool
    proc: subprocess.Popen
    started: float = field(default_factory=time.monotonic)
    pending_req: dict[str, Any] | None = None
    request_index: int = -1
    reply: Future[tuple[int, bytes]] | None = None
    observation: dict[str, Any] = field(default_factory=dict)
    actions: list[list[float]] = field(default_factory=list)
    episode_fd: int | None = None
    cache_fd: int | None = None

    @property
    def episode(self) -> Path:
        return self.attempt / 'episode'

    @property
    def info(self) -> dict[str, Any]:
        return dict(
            candidate=self.candidate,
            public_seed=self.seed,
            native_output=str(self.episode))


@ENVIRONMENTS.register_module()
class HandsOnEnvironment(SingleEnvironmentAdapter):
    """Run official ``handson-eval-v1`` trials through FluxThemis.

    Each candidate runs in a native evaluator process. Its localhost policy
    requests drive reset and step. The official suite owns seeds, terminal
    receipts and the six-pass submission layout. Upstream benchmark:
    https://github.com/llltttwww/HandsOn.

    Args:
        suite: Task subset selector (``'all'``, ``'core'``, ``'transfer'``, or
            ``'s1'`` for the 10-task Core development subset).
        tasks: Optional explicit sequence of task IDs overriding ``suite``.
        output_dir: Suite run directory holding ``SUITE.json`` and ``trials/``.
        action_horizon: Executed EEF52 steps and camera stride per replan.
        renders_per_view: Ray-traced passes per camera view (``6`` for official
            ``handson-eval-v1`` runs; ``3`` for faster development subsets).
        max_attempts: Maximum non-interrupted attempts per candidate before
            failing the evaluation run.
        native_timeout_s: Maximum wait for a native transition. On reset the
            previous evaluator's exit and the first observation share it.
        allow_dirty_evaluator: Allow running against a modified HandsOn tree
            for local debugging (never valid for leaderboard submission).
        render_device_map: Optional mapping from CUDA device token to physical
            Vulkan adapter index when the two ordinals differ.
    """

    supports_native_video_recording = True

    def __init__(
        self,
        suite: str = 'all',
        tasks: Sequence[str] | None = None,
        output_dir: str | Path | None = None,
        action_horizon: int = 16,
        renders_per_view: int = NATIVE_RENDERS_PER_VIEW,
        max_attempts: int = 3,
        native_timeout_s: float = 900.0,
        allow_dirty_evaluator: bool = False,
        render_device_map: Mapping[str, int] | None = None,
    ) -> None:
        if suite not in SUITES:
            raise ValueError(f'suite must be one of {SUITES}, got {suite!r}')
        self.suite = suite
        if tasks is None and suite == 's1':
            tasks = S1_TASKS
        self.task_ids = None if tasks is None else tuple(map(str, tasks))
        if self.task_ids is not None and (not self.task_ids or len(
                set(self.task_ids)) != len(self.task_ids)):
            raise ValueError('tasks must be a non-empty unique sequence')
        self.output_dir = Path(output_dir or 'work_dirs/handson/native')
        self.configured_output = output_dir is not None
        self.action_horizon = _bounded_count(action_horizon, 'action_horizon',
                                             100)
        self.renders_per_view = _bounded_count(renders_per_view,
                                               'renders_per_view', 16)
        self.max_attempts = positive_integer(max_attempts, 'max_attempts')
        if not native_timeout_s > 0:
            raise ValueError('native_timeout_s must be positive')
        self.native_timeout_s = float(native_timeout_s)
        if not isinstance(allow_dirty_evaluator, bool):
            raise TypeError('allow_dirty_evaluator must be a boolean')
        self.allow_dirty_evaluator = allow_dirty_evaluator
        self.render_device_map = (None if render_device_map is None else {
            str(k): int(v)
            for k, v in render_device_map.items()
        })

        self.worker_id = 'standalone'
        self.run_id = 'local'
        self._assigned_device: str | None = None
        self._renderer_gpu: int | None = None
        self.keep_videos = False

        self._evaluator_commit: str | None = None
        self._first_commit: str | None = None
        self._resources = ExitStack()
        self._candidate_files = ExitStack()
        self._policy_args: list[str] = []

        self._condition = threading.Condition()
        self._trial: _TrialBridge | None = None
        self.info: dict[str, Any] = {}

    def configure_worker(self, worker_id: str, run_id: str) -> None:
        """Record the FluxThemis worker and deployment identifiers."""
        self.worker_id = str(worker_id)
        self.run_id = str(run_id)

    def configure_simulator_device(self, device_id: str) -> None:
        """Resolve the physical Vulkan adapter index for the assigned GPU."""
        token = str(device_id)
        if not (token.isdecimal()
                or re.fullmatch(r'GPU-[A-Za-z0-9-]+', token)):
            raise ValueError(f'Invalid simulator device token {token!r}')
        self._assigned_device = token
        if self.render_device_map is not None:
            if token not in self.render_device_map:
                raise ValueError(
                    f'Assigned GPU {token!r} missing from render_device_map')
            self._renderer_gpu = self.render_device_map[token]
        elif token.isdecimal():
            self._renderer_gpu = int(token)
        else:
            raise ValueError(
                'GPU UUID assignment requires render_device_map for Vulkan')

    def configure_video_recording(self, enabled: bool,
                                  output_dir: str | None) -> None:
        """Configure native MP4 retention and fallback output root."""
        self.keep_videos = bool(enabled)
        if enabled and output_dir and not self.configured_output:
            self.output_dir = Path(output_dir)

    @cached_property
    def _lb(self):
        return check_suite_interfaces()

    @cached_property
    def _manifest(self):
        return self._lb.manifest(TRACK)

    @cached_property
    def _plans(self) -> dict[str, dict[str, Any]]:
        if self.task_ids is not None:
            by_task = {row['task']: row for row in self._manifest}
            unknown = sorted(set(self.task_ids) - set(by_task))
            if unknown:
                raise ValueError(f'Unknown HandsOn tasks: {unknown}')
            return {task: by_task[task] for task in self.task_ids}
        return {
            row['task']: row
            for row in self._manifest
            if self.suite == 'all' or row['suite'] == self.suite
        }

    def validate_layouts(
        self,
        episodes_per_task: int = 1,
        overrides: Mapping[str, int] | None = None,
    ) -> dict[str, int]:
        """Verify selected tasks and trial quotas against the track plan."""
        overrides = dict(overrides or {})
        counts: dict[str, int] = {}
        for task, plan in self._plans.items():
            requested = int(overrides.get(task, episodes_per_task))
            if requested > plan['trials']:
                raise ValueError(
                    f'{task} requests {requested} trials, exceeding planned '
                    f"{plan['trials']}")
            counts[task] = int(plan['max_candidates'])
        return counts

    def setup(self) -> None:
        """Validate suite interfaces, prepare ``output_dir``, and bind HTTP."""
        self._prepare_suite_dir()
        self._start_http_server()

    def _evaluator_args(self) -> list[str]:
        stride = str(self.action_horizon)
        return [
            '--action-horizon', stride, '--render-stride', stride,
            '--history-stride', stride
        ]

    def _prepare_suite_dir(self) -> None:
        from handson.evaluation import suite

        self.output_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.output_dir / '.suite.lock'
        eval_args = self._evaluator_args()
        with lock_path.open('w') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            official = self.renders_per_view == NATIVE_RENDERS_PER_VIEW
            conflict = self.output_dir / ('DEV_SUITE.json'
                                          if official else 'SUITE.json')
            if conflict.exists():
                raise RuntimeError(f'{conflict} is incompatible with '
                                   f'renders_per_view={self.renders_per_view}')
            if official:
                args = SimpleNamespace(
                    track=TRACK, allow_dirty=self.allow_dirty_evaluator)
                try:
                    identity, evaluators = suite._prepare_run(
                        self.output_dir, self._manifest, args, eval_args)
                except SystemExit as exc:
                    raise RuntimeError(str(exc)) from exc
                self._evaluator_commit = identity['git_commit']
                self._first_commit = evaluators[0]['git_commit']
                return

            identity = self._lb.evaluator_identity()
            self._evaluator_commit = identity['git_commit'] or 'dev'
            self._first_commit = self._evaluator_commit
            dev_file = self.output_dir / 'DEV_SUITE.json'
            settings = dict(
                renders_per_view=self.renders_per_view,
                evaluator_args=eval_args)
            if dev_file.is_file():
                existing = json.loads(dev_file.read_text())
                if any(existing.get(k) != v for k, v in settings.items()):
                    raise RuntimeError(
                        f'{self.output_dir} holds incompatible dev settings')
            else:
                atomic_json(
                    dev_file,
                    dict(
                        schema=DEV_RUN_SCHEMA,
                        protocol=self._lb.PROTOCOL,
                        track=TRACK,
                        **settings))

    def _start_http_server(self) -> None:
        if self._policy_args:
            return
        metadata = json.dumps({
            'transport': TRANSPORT,
            'action_horizon': self.action_horizon,
            'history_frames': 1,
            'history_stride': self.action_horizon,
            'checkpoint': f'fluxthemis:{self.run_id}',
        }).encode()
        predict = self._handle_http_predict

        class _Handler(BaseHTTPRequestHandler):

            def log_message(self, fmt: str, *args: Any) -> None:
                del fmt, args

            def _respond(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._respond(200, metadata)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get('Content-Length', '0'))
                self._respond(*predict(self.rfile.read(length)))

        with ExitStack() as stack:
            self._output_fd = stack.enter_context(
                _directory(self.output_dir.resolve(strict=True)))
            metadata_file = stack.enter_context(
                tempfile.NamedTemporaryFile(suffix='.json'))
            metadata_file.write(metadata)
            metadata_file.flush()
            server = stack.enter_context(
                ThreadingHTTPServer(('127.0.0.1', 0), _Handler))
            thread = threading.Thread(
                target=server.serve_forever,
                daemon=True,
                name=f'handson-http-{self.worker_id}')
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
            self._resources = stack.pop_all()
            self._policy_args = [
                '--policy-url', f'http://127.0.0.1:{server.server_port}',
                '--policy-metadata', metadata_file.name
            ]

    def _handle_http_predict(self, raw: bytes) -> tuple[int, bytes]:
        with self._condition:
            trial = self._trial
            if trial is None:
                return 503, b'{"error":"no active trial"}'
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                index = int(archive['request'])
                reply = trial.reply
                if index == trial.request_index + 1 and (reply is None
                                                         or reply.done()):
                    packet = {key: archive[key] for key in ('state', *VIEWS)}
                    packet['prompt'] = str(archive['prompt'].item())
                    trial.pending_req = packet
                    trial.request_index = index
                    trial.reply = reply = Future()
                    self._condition.notify()
                elif index != trial.request_index or reply is None:
                    return 409, b'{"error":"unexpected request index"}'
        # A native retry waits on the same reply as the original POST.
        return reply.result()

    def tasks(self) -> list[TaskSpec]:
        """Return selected ``handson-eval-v1`` tasks in canonical order."""
        return [TaskSpec(task) for task in self._plans]

    def _lock_candidate(self, files: ExitStack, task_id: str, candidate: int,
                        deadline: float):
        folder = self._lb.trial_dir(self.output_dir, task_id, candidate)
        parts = ('trials', task_id, f'{candidate:03d}')
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', task_id)
                or folder.relative_to(self.output_dir).parts != parts):
            raise ValueError(f'Unexpected HandsOn candidate path: {folder}')
        parent = self._output_fd
        for name in parts:
            with suppress(FileExistsError):
                os.mkdir(name, dir_fd=parent)
            parent = files.enter_context(_directory(name, parent))
        lock = os.open(
            '.fluxthemis.lock',
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent)
        files.callback(os.close, lock)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f'Timed out waiting for HandsOn candidate: {folder}')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(min(0.1, remaining))
        if not os.path.samestat(
                os.fstat(parent), folder.stat(follow_symlinks=False)):
            raise RuntimeError(
                f'HandsOn candidate directory changed: {folder}')
        return folder, parent, lock

    def _prepare_candidate(
            self, files: ExitStack, task_id: str, candidate: int, seed: int,
            deadline: float) -> tuple[Path, int, int, bool] | CaseRejection:
        lb = self._lb
        folder, parent, lock = self._lock_candidate(files, task_id, candidate,
                                                    deadline)
        identity = dict(task=task_id, candidate=candidate, seed=seed)
        rejected_episode = None
        used = 0
        superseded = []
        names = sorted(
            name for name in os.listdir(parent)
            if re.fullmatch(r'attempt_[0-9]{2}', name))
        for name in names:
            attempt = Path(f'/proc/self/fd/{parent}') / name
            if attempt.is_symlink():
                raise ValueError(
                    f'Unexpected HandsOn attempt symlink: {folder / name}')
            if not attempt.is_dir():
                continue
            record = attempt / 'ATTEMPT.json'
            episode = attempt / 'episode'
            if any(path.is_symlink()
                   for path in (record, episode, episode / 'RESULT.json',
                                episode / 'ERROR.json')):
                raise ValueError(
                    f'Unexpected linked HandsOn attempt data: {folder / name}')
            state = lb.attempt_state(attempt)
            if not record.is_file():
                if state in ('complete', lb.SKIPPED):
                    superseded.append(name)
                continue
            data = json.loads(record.read_text())
            if not isinstance(data, dict) or any(
                    data.get(key, value) != value
                    for key, value in identity.items()):
                raise ValueError(
                    f'Mismatched HandsOn attempt receipt: {folder / name}')
            if state == 'complete':
                superseded.append(name)
                continue
            if state == lb.SKIPPED:
                rejected_episode = folder / name / 'episode'
                break
            commit = data.get('evaluator_commit') or self._first_commit
            if (data.get('exit_code') != 'interrupted'
                    and commit == self._evaluator_commit):
                used += 1
        if rejected_episode is None and used >= self.max_attempts:
            raise RuntimeError(
                f'HandsOn {task_id} candidate {candidate:03d} exhausted '
                f'{self.max_attempts} attempts')
        # The first completion or native reset rejection decides the candidate.
        for old in superseded:
            os.rename(
                old,
                f'superseded-{old}-{uuid4().hex}',
                src_dir_fd=parent,
                dst_dir_fd=parent)
        if rejected_episode is not None:
            return CaseRejection({
                'task': task_id,
                'candidate': candidate,
                'public_seed': seed,
                'reason': lb.SKIPPED,
                'native_output': str(rejected_episode),
            })
        available = (f'attempt_{i:02d}' for i in range(100))
        name = next((n for n in available if n not in names), None)
        if name is None:
            if not superseded:
                raise RuntimeError(
                    f'No available native attempt number in {folder}')
            name = superseded[0]
        os.mkdir(name, dir_fd=parent)
        fd = files.enter_context(_directory(name, parent))
        return folder / name, fd, lock, used + 1 < self.max_attempts

    def _build_command(
            self, task_id: str, seed: int,
            episode_dir: Path) -> tuple[list[str], dict[str, str] | None]:
        assert self._policy_args
        module, env = _NATIVE_MODULE, None
        if (self.renders_per_view != NATIVE_RENDERS_PER_VIEW
                or self._renderer_gpu not in (None, 0)):
            module = f'{__package__}.handson_worker'
            env = os.environ.copy()
            env[_RENDERS_ENV] = str(self.renders_per_view)
            env[_RENDERER_GPU_ENV] = ('' if self._renderer_gpu is None else
                                      str(self._renderer_gpu))
        python = [sys.executable, *(['-I'] if sys.flags.isolated else [])]
        return [
            *python, '-m', module, '--task', task_id, '--seed',
            str(seed), '--output',
            str(episode_dir), *self._policy_args, *self._evaluator_args()
        ], env

    def _stop_trial(self, *, exit_override: str | None = None) -> int | None:
        with self._condition:
            trial, self._trial = self._trial, None
            if trial is None:
                return None
            if trial.reply is not None and not trial.reply.done():
                trial.reply.set_result((503, b'{"error":"trial aborted"}'))
        if trial.proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(trial.proc.pid, signal.SIGTERM)
            try:
                trial.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(trial.proc.pid, signal.SIGKILL)
        code = trial.proc.wait()
        atomic_json(
            Path(f'/proc/self/fd/{trial.attempt_fd}') / 'ATTEMPT.json',
            dict(
                task=trial.task_id,
                candidate=trial.candidate,
                seed=trial.seed,
                evaluator_commit=self._evaluator_commit,
                gpu=self._assigned_device or '0',
                exit_code=exit_override or code,
                wall_seconds=round(time.monotonic() - trial.started, 3),
                finished_utc=utc_now()))
        return code

    def _interruption(self, trial: _TrialBridge,
                      reason: str) -> EpisodeInterruption:
        if trial.can_retry:
            return EpisodeInterruption(
                dict(trial.info, task=trial.task_id, reason=reason))
        raise RuntimeError(f'HandsOn trial failed after {self.max_attempts} '
                           f'attempts ({reason}): {trial.episode}')

    def _next_transition(
            self, trial: _TrialBridge, deadline: float
    ) -> StepResult | CaseRejection | EpisodeInterruption:
        """Wait for the next observation, native exit or request timeout."""
        with self._condition:
            while trial.pending_req is None and trial.proc.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=min(0.05, remaining))
            packet, trial.pending_req = trial.pending_req, None
        if packet is not None:
            trial.observation = self._parse_observation(packet)
            steps = 0 if trial.request_index == 0 else self.action_horizon
            return StepResult(
                trial.observation, info=self.info, executed_steps=steps)
        if trial.proc.poll() is None:
            self._stop_trial(exit_override='timeout')
            return self._interruption(
                trial, f'HandsOn evaluator stalled for '
                f'{self.native_timeout_s:g}s: {trial.episode}')

        code = self._stop_trial()
        if trial.request_index < 0:
            state = self._lb.attempt_state(trial.attempt)
            if state == self._lb.SKIPPED:
                return CaseRejection(
                    dict(trial.info, task=trial.task_id, reason=state))
            return self._interruption(trial, state)
        if code != 0 or not self._lb.attempt_complete(trial.attempt):
            return self._interruption(trial, f'exit_code={code}')
        return self._completed_trial(trial)

    def _parse_observation(self, packet: dict[str, Any]) -> dict[str, Any]:
        prompt = packet.pop('prompt')
        if self.info.setdefault('task_description', prompt) != prompt:
            self._stop_trial(exit_override='protocol_error')
            raise ValueError('HandsOn prompt changed mid-episode')
        _eef52(packet['state'])
        for name in VIEWS:
            rgb = packet[name]
            width = 854 if name == 'front' else 848
            if rgb.shape != (480, width, 3) or rgb.dtype != np.uint8:
                raise ValueError(f'Invalid HandsOn RGB frame for {name}')
        return packet

    def reset(
        self,
        task: TaskSpec,
        episode_index: int,
        *,
        environment_seed: int | None,
        environment_case_index: int | None,
    ) -> tuple[dict[str, Any],
               dict[str, Any]] | CaseRejection | EpisodeInterruption:
        """Launch the candidate trial and return its initial observation."""
        del environment_seed
        if not self._policy_args:
            raise RuntimeError('HandsOn requires setup() before reset()')
        self._candidate_files.close()
        self.info = {}

        plan = self._plans.get(task.task_id)
        if plan is None:
            raise ValueError(f'Task {task.task_id!r} is not configured')
        if environment_case_index is None:
            raise ValueError(
                'HandsOnEnvironment requires environment_case_index')
        candidate = int(environment_case_index)
        if not 0 <= candidate < plan['max_candidates']:
            raise RuntimeError(
                f"{task.task_id} candidate {candidate} exceeds budget "
                f"{plan['max_candidates']}")
        seed = self._lb.public_seed(task.task_id, candidate)

        deadline = time.monotonic() + self.native_timeout_s
        with ExitStack() as files:
            prepared = self._prepare_candidate(files, task.task_id, candidate,
                                               seed, deadline)
            if isinstance(prepared, CaseRejection):
                return prepared
            attempt, attempt_fd, lock, can_retry = prepared
            cmd, env = self._build_command(task.task_id, seed,
                                           attempt / 'episode')
            console_path = Path(f'/proc/self/fd/{attempt_fd}') / 'console.txt'
            with self._condition, console_path.open('x') as console:
                proc = subprocess.Popen(
                    cmd,
                    stdout=console,
                    stderr=subprocess.STDOUT,
                    env=env,
                    # Keep the claim while the native supervisor is alive.
                    pass_fds=(lock, ),
                    start_new_session=True,
                )
                trial = _TrialBridge(task.task_id, episode_index, candidate,
                                     seed, attempt, attempt_fd, can_retry,
                                     proc)
                self._trial = trial
            files.callback(self._stop_trial, exit_override='interrupted')
            self.info = trial.info
            first = self._next_transition(trial, deadline)
            if not isinstance(first, StepResult):
                return first
            trial.episode_fd = files.enter_context(
                _directory('episode', attempt_fd))
            try:
                trial.cache_fd = files.enter_context(
                    _directory('scene-cache', trial.episode_fd))
            except FileNotFoundError:
                pass
            except OSError as exc:
                warnings.warn(
                    f'Keeping HandsOn scene cache at {trial.episode}: {exc}',
                    RuntimeWarning,
                    stacklevel=2)
            self._candidate_files = files.pop_all()
            return first.observation, self.info.copy()

    def step(self,
             action: Any) -> StepResult | CaseRejection | EpisodeInterruption:
        """Buffer ``action_horizon`` commands and dispatch one chunk."""
        trial = self._trial
        if trial is None or trial.reply is None:
            raise RuntimeError('step() called without an active HandsOn trial')

        trial.actions.append(_eef52(action).tolist())
        if len(trial.actions) < self.action_horizon:
            return StepResult(
                trial.observation, info=self.info, executed_steps=0)

        body = json.dumps({'actions': trial.actions}).encode()
        trial.actions.clear()
        with self._condition:
            trial.reply.set_result((200, body))

        return self._next_transition(trial,
                                     time.monotonic() + self.native_timeout_s)

    def _completed_trial(self, trial: _TrialBridge) -> StepResult:
        from PIL import Image

        episode_dir = trial.episode
        if trial.episode_fd is None or not os.path.samestat(
                os.fstat(trial.episode_fd),
                episode_dir.stat(follow_symlinks=False)):
            raise RuntimeError(
                f'HandsOn episode directory changed: {episode_dir}')
        row = self._lb.collect_row(self.output_dir, self._plans[trial.task_id],
                                   trial.episode_index, trial.candidate)
        receipt = episode_dir / 'RESULT.json'
        if receipt.is_symlink() or row['scored_attempt'] != trial.attempt.name:
            raise ValueError(f'Unexpected HandsOn result for {trial.attempt}')
        result = json.loads(receipt.read_text())
        steps = result.get('steps')
        low = trial.request_index * self.action_horizon
        if type(steps
                ) is not int or not low < steps <= low + self.action_horizon:
            raise ValueError(f'Incomplete HandsOn result: {episode_dir}')
        final = json.loads((episode_dir / 'FINAL_STATE.json').read_text())
        observation: dict[str, Any] = {
            'state': np.asarray(final['state'], dtype=np.float32)
        }
        for role, name in zip(NATIVE_VIEWS, VIEWS):
            frame_path = episode_dir / f'frame_{steps:05d}_000_{role}.png'
            with Image.open(frame_path) as image:
                observation[name] = np.asarray(image.convert('RGB'))
        reason = result['stop_reason']
        self.info.update(
            native_steps=steps,
            native_stop_reason=reason,
            native_wall_seconds=result['wall_seconds'],
            native_trial_status=row['status'],
        )
        if row['status'] != 'scored':
            self.info['native_trial_reason'] = row['reason']
        timeout = reason in ('native_horizon', 'native_truncated')
        transition = StepResult(
            observation,
            reward=float(result['native_return']['reward']),
            terminated=not timeout,
            truncated=timeout,
            success=row['status'] == 'scored' and row['success'] is True,
            info=self.info,
            executed_steps=steps - low,
        )
        self._finish_artifacts(trial, scored=row['status'] == 'scored')
        return transition

    def _finish_artifacts(self, trial: _TrialBridge, *, scored: bool) -> None:
        """Apply retention only inside this worker's original attempt."""
        videos = []
        episode = trial.episode_fd
        assert episode is not None
        try:
            with suppress(FileNotFoundError), _directory(
                    'policy_000', episode) as policy:
                for name in sorted(os.listdir(policy)):
                    if name.endswith('.mp4'):
                        if self.keep_videos:
                            videos.append(
                                str(trial.episode / 'policy_000' / name))
                        else:
                            os.unlink(name, dir_fd=policy)
            if scored and trial.cache_fd is not None:
                with suppress(FileNotFoundError):
                    _remove_cache_tree(episode, 'scene-cache',
                                       os.fstat(trial.cache_fd))
        except OSError as exc:
            warnings.warn(
                f'Skipped HandsOn cleanup at {trial.episode}: {exc}',
                RuntimeWarning,
                stacklevel=2)
        if self.keep_videos:
            self.info['video_paths'] = videos

    def finalize_episode(self, slot: int, *, success: bool,
                         termination_reason: str) -> dict[str, Any]:
        """Release the candidate and report retained native videos."""
        del success
        self._require_slot(slot)
        self._candidate_files.close()
        if termination_reason in ('case_rejected', 'interrupted'):
            return {}
        if 'native_trial_status' not in self.info:
            raise RuntimeError('No validated HandsOn result: '
                               f"{self.info.get('native_output')}")
        if self.keep_videos:
            return {'video_paths': self.info['video_paths']}
        return {}

    def close(self) -> None:
        """Stop any running evaluator subprocess and shut down HTTP."""
        try:
            self._candidate_files.close()
        finally:
            self._resources.close()
            self._policy_args.clear()
