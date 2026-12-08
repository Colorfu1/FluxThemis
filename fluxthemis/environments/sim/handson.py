"""HandsOn ``handson-eval-v1`` evaluation adapter for FluxThemis."""

from __future__ import annotations

import fcntl
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from fluxthemis.engines.runners.evaluation import utc_now
from fluxthemis.engines.runners.resume import atomic_json
from fluxthemis.engines.utils import ENVIRONMENTS
from fluxthemis.environments.base import SingleEnvironmentAdapter
from fluxthemis.structures import (CaseRejection, EpisodeInterruption,
                                   StepResult, TaskSpec)

TRACK = 'multi_task'
DEV_RUN_SCHEMA = 'fluxthemis_handson_dev_v1'
TRANSPORT = 'http_physical_eef52'
NATIVE_RENDERS_PER_VIEW = 6
DEFAULT_ACTION_HORIZON = 16
MAX_ACTION_HORIZON = 100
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
_LEADERBOARD_ATTRS = ('manifest', 'public_seed', 'trial_dir', 'attempt_dirs',
                      'attempt_complete', 'attempt_state', 'collect_row')


class NativeStallError(RuntimeError):
    """Raised when the native evaluator stops responding without exiting."""


def validate_action_horizon(value: int) -> int:
    """Validate an integer action/render horizon in ``[1, 100]``."""
    if (isinstance(value, bool) or not isinstance(value, int)
            or not 1 <= value <= MAX_ACTION_HORIZON):
        raise ValueError(
            f'action_horizon must be an int in [1, {MAX_ACTION_HORIZON}], '
            f'got {value!r}')
    return value


def validate_renders_per_view(value: int) -> int:
    """Validate an integer camera render pass count in ``[1, 16]``."""
    if isinstance(
            value,
            bool) or not isinstance(value, int) or not (1 <= value <= 16):
        raise ValueError(
            f'renders_per_view must be an int in [1, 16], got {value!r}')
    return value


def validate_suite(value: str) -> str:
    """Validate a HandsOn suite selector."""
    if not isinstance(value, str) or value not in SUITES:
        raise ValueError(f'suite must be one of {SUITES}, got {value!r}')
    return value


@dataclass
class _TrialBridge:
    """Thread-safe handoff between one native trial and ``reset``/``step``."""

    task_id: str
    episode_index: int
    candidate: int
    seed: int
    attempt: Path
    can_retry: bool
    proc: subprocess.Popen
    started: float = field(default_factory=time.monotonic)
    cond: threading.Condition = field(default_factory=threading.Condition)
    post_lock: threading.Lock = field(default_factory=threading.Lock)
    pending_req: dict[str, Any] | None = None
    last_reply: tuple[int, bytes] | None = None
    aborted: bool = False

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

    Starts a localhost ``http_physical_eef52`` endpoint and spawns one isolated
    native ``handson.evaluation`` process per candidate trial, matching the
    official ``handson.evaluation.suite`` directory layout, public candidate
    seeds, ``RecordingOriginStabilityError`` skipping, retry budget, and
    terminal receipt checks. When ``renders_per_view == 6``, ``output_dir`` is
    a complete ``handson_suite_run_v2`` directory ready for
    ``python -m handson.evaluation.suite summarize``. Upstream benchmark:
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
        native_timeout_s: Maximum seconds to wait for a native HTTP request or
            process exit before terminating a stalled evaluator.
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
        action_horizon: int = DEFAULT_ACTION_HORIZON,
        renders_per_view: int = NATIVE_RENDERS_PER_VIEW,
        max_attempts: int = 3,
        native_timeout_s: float = 900.0,
        allow_dirty_evaluator: bool = False,
        render_device_map: Mapping[str, int] | None = None,
    ) -> None:
        self.suite = validate_suite(suite)
        if tasks is not None:
            task_list = tuple(str(t) for t in tasks)
            if not task_list or len(set(task_list)) != len(task_list):
                raise ValueError('tasks must be a non-empty unique sequence')
            self.task_ids: tuple[str, ...] | None = task_list
        else:
            self.task_ids = None
        self.output_dir = Path(output_dir or 'work_dirs/handson/native')
        self.configured_output = output_dir is not None
        self.action_horizon = validate_action_horizon(action_horizon)
        self.renders_per_view = validate_renders_per_view(renders_per_view)
        if (isinstance(max_attempts, bool)
                or not isinstance(max_attempts, int) or max_attempts < 1):
            raise ValueError('max_attempts must be a positive int')
        self.max_attempts = max_attempts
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

        self._lb: Any = None
        self._plans: dict[str, dict[str, Any]] = {}
        self._evaluator_commit: str | None = None
        self._first_commit: str | None = None
        self._resources = ExitStack()
        self._policy_args: list[str] = []

        self._trial_lock = threading.Lock()
        self._trial: _TrialBridge | None = None
        self._chunk: list[np.ndarray] = []
        self._chunks_sent = 0
        self._obs: dict[str, Any] = {}
        self.info: dict[str, Any] = {}
        self.complete = False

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

    def _selected_plans(self, lb: Any) -> list[dict[str, Any]]:
        manifest = lb.manifest(TRACK)
        by_task = {row['task']: row for row in manifest}
        if self.task_ids is not None:
            unknown = sorted(set(self.task_ids) - set(by_task))
            if unknown:
                raise ValueError(f'Unknown HandsOn tasks: {unknown}')
            return [by_task[t] for t in self.task_ids]
        if self.suite == 'all':
            return manifest
        if self.suite == 's1':
            return [by_task[t] for t in S1_TASKS]
        return [row for row in manifest if row['suite'] == self.suite]

    def validate_layouts(
        self,
        episodes_per_task: int = 1,
        overrides: Mapping[str, int] | None = None,
    ) -> dict[str, int]:
        """Verify selected tasks and trial quotas against the track plan."""
        from handson.evaluation import leaderboard as lb

        overrides = dict(overrides or {})
        counts: dict[str, int] = {}
        for plan in self._selected_plans(lb):
            task = plan['task']
            requested = int(overrides.get(task, episodes_per_task))
            if requested > plan['trials']:
                raise ValueError(
                    f'{task} requests {requested} trials, exceeding planned '
                    f"{plan['trials']}")
            counts[task] = int(plan['max_candidates'])
        return counts

    def setup(self) -> None:
        """Validate suite interfaces, prepare ``output_dir``, and bind HTTP."""
        from handson.evaluation import leaderboard as lb

        if getattr(lb, 'PROTOCOL', None) != 'handson-eval-v1' or not all(
                hasattr(lb, name) for name in _LEADERBOARD_ATTRS):
            raise RuntimeError(
                'Incompatible HandsOn evaluation suite; expected '
                'handson-eval-v1 leaderboard interfaces')
        self._lb = lb
        all_plans = lb.manifest(TRACK)
        self._plans = {row['task']: row for row in all_plans}
        self._prepare_suite_dir(all_plans)
        self._start_http_server()

    def _evaluator_args(self) -> list[str]:
        stride = str(self.action_horizon)
        return [
            '--action-horizon', stride, '--render-stride', stride,
            '--history-stride', stride
        ]

    def _prepare_suite_dir(self, all_plans: list[dict[str, Any]]) -> None:
        from handson.evaluation import suite

        self.output_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.output_dir / '.suite.lock'
        eval_args = self._evaluator_args()
        suite_args = SimpleNamespace(
            track=TRACK, allow_dirty=self.allow_dirty_evaluator)
        with lock_path.open('w') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            dev_file = self.output_dir / 'DEV_SUITE.json'
            suite_file = self.output_dir / 'SUITE.json'
            if self.renders_per_view == NATIVE_RENDERS_PER_VIEW:
                if dev_file.exists():
                    raise RuntimeError(
                        f'{self.output_dir} holds a non-official '
                        'renders_per_view run; choose a fresh output_dir')
                try:
                    identity, evaluators = suite._prepare_run(
                        self.output_dir, all_plans, suite_args, eval_args)
                except SystemExit as exc:
                    raise RuntimeError(str(exc)) from exc
                self._evaluator_commit = identity['git_commit']
                self._first_commit = evaluators[0]['git_commit']
                return

            if suite_file.exists():
                raise RuntimeError(
                    f'{self.output_dir} holds an official 6-pass SUITE.json; '
                    'choose a separate output_dir for '
                    f'renders_per_view={self.renders_per_view}')
            assert self._lb is not None
            source = self._lb.identify_source()
            identity = self._lb.evaluator_identity(source)
            self._evaluator_commit = identity['git_commit'] or 'dev'
            self._first_commit = self._evaluator_commit
            if dev_file.is_file():
                existing = json.loads(dev_file.read_text())
                if (existing.get('renders_per_view') != self.renders_per_view
                        or existing.get('evaluator_args') != eval_args):
                    raise RuntimeError(
                        f'{self.output_dir} holds incompatible dev settings')
            else:
                atomic_json(
                    dev_file,
                    dict(
                        schema=DEV_RUN_SCHEMA,
                        protocol=self._lb.PROTOCOL,
                        track=TRACK,
                        renders_per_view=self.renders_per_view,
                        evaluator_args=eval_args,
                    ))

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
            folder = stack.enter_context(
                tempfile.TemporaryDirectory(prefix='handson-meta-'))
            path = Path(folder) / 'policy_metadata.json'
            path.write_bytes(metadata)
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
                '--policy-metadata',
                str(path)
            ]

    def _handle_http_predict(self, raw: bytes) -> tuple[int, bytes]:
        with self._trial_lock:
            trial = self._trial
        if trial is None:
            return 503, b'{"error":"no active trial"}'
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            req_index = int(archive['request'])
            packet = {key: archive[key] for key in ('state', *VIEWS)}
            packet['prompt'] = str(archive['prompt'].item())
        # A timed-out HTTP client can retry while its first POST is pending.
        with trial.post_lock, trial.cond:
            if trial.aborted:
                return 503, b'{"error":"trial aborted"}'
            previous = trial.last_reply
            if previous is not None and req_index == previous[0]:
                return 200, previous[1]
            expected = 0 if previous is None else previous[0] + 1
            if req_index != expected:
                return 409, b'{"error":"unexpected request index"}'
            trial.pending_req = packet
            trial.cond.notify_all()
            trial.cond.wait_for(
                lambda: trial.aborted or trial.last_reply is not previous)
            if trial.aborted:
                return 503, b'{"error":"trial aborted"}'
            return 200, trial.last_reply[1]

    def tasks(self) -> list[TaskSpec]:
        """Return selected ``handson-eval-v1`` tasks in canonical order."""
        assert self._lb is not None
        return [
            TaskSpec(plan['task']) for plan in self._selected_plans(self._lb)
        ]

    def _prepare_candidate(self, task_id: str, candidate: int,
                           seed: int) -> tuple[Path, bool] | CaseRejection:
        assert self._lb is not None
        lb = self._lb
        folder = lb.trial_dir(self.output_dir, task_id, candidate)
        used = 0
        for attempt in lb.attempt_dirs(self.output_dir, task_id, candidate):
            record = attempt / 'ATTEMPT.json'
            if not record.is_file():
                shutil.rmtree(attempt)
                continue
            state = lb.attempt_state(attempt)
            if state == lb.SKIPPED:
                return CaseRejection({
                    'task': task_id,
                    'candidate': candidate,
                    'public_seed': seed,
                    'reason': state,
                    'native_output': str(attempt / 'episode'),
                })
            if state == 'complete':
                # Only possible if a prior worker exited between ATTEMPT.json
                # and coordinator acknowledgement; replace cleanly on retry.
                shutil.rmtree(attempt)
                continue
            data = json.loads(record.read_text())
            commit = data.get('evaluator_commit') or self._first_commit
            if (data.get('exit_code') != 'interrupted'
                    and commit == self._evaluator_commit):
                used += 1
        if used >= self.max_attempts:
            raise RuntimeError(
                f'HandsOn {task_id} candidate {candidate:03d} exhausted '
                f'{self.max_attempts} attempts')
        index = 0
        while (folder / f'attempt_{index:02d}').exists():
            index += 1
        attempt = folder / f'attempt_{index:02d}'
        attempt.mkdir(parents=True, exist_ok=False)
        return attempt, used + 1 < self.max_attempts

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
        with self._trial_lock:
            trial, self._trial = self._trial, None
        if trial is None:
            return None
        with trial.cond:
            trial.aborted = True
            trial.cond.notify_all()
        if trial.proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(trial.proc.pid, signal.SIGTERM)
            try:
                trial.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(trial.proc.pid, signal.SIGKILL)
        code = trial.proc.wait()
        assert self._lb is not None
        if self._lb.attempt_complete(trial.attempt):
            cache = trial.episode / 'scene-cache'
            if cache.exists():
                shutil.rmtree(cache)
        attempt_file = trial.attempt / 'ATTEMPT.json'
        if not attempt_file.exists():
            atomic_json(
                attempt_file,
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
                      reason: str | NativeStallError) -> EpisodeInterruption:
        if trial.can_retry:
            return EpisodeInterruption(
                dict(trial.info, task=trial.task_id, reason=str(reason)))
        if isinstance(reason, NativeStallError):
            raise reason
        raise RuntimeError(f'HandsOn trial failed after {self.max_attempts} '
                           f'attempts ({reason}): {trial.episode}')

    def _wait_for_packet(
            self, trial: _TrialBridge
    ) -> dict[str, Any] | EpisodeInterruption | None:
        deadline = time.monotonic() + self.native_timeout_s
        while True:
            with trial.cond:
                if trial.pending_req is not None:
                    packet, trial.pending_req = trial.pending_req, None
                    return packet
                if trial.proc.poll() is not None:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                trial.cond.wait(timeout=min(0.05, remaining))
        self._stop_trial(exit_override='timeout')
        return self._interruption(
            trial,
            NativeStallError(
                f'HandsOn evaluator stalled for {self.native_timeout_s:g}s: '
                f'{trial.episode}'))

    def _parse_observation(self, packet: Mapping[str, Any]) -> dict[str, Any]:
        state = np.asarray(packet['state'])
        if (state.dtype != np.float32 or state.shape != (52, )
                or not np.isfinite(state).all()):
            raise ValueError('Invalid measured HandsOn EEF52 state')
        obs: dict[str, Any] = {'state': state}
        for name in VIEWS:
            rgb = np.asarray(packet[name])
            width = 854 if name == 'front' else 848
            if rgb.shape != (480, width, 3) or rgb.dtype != np.uint8:
                raise ValueError(f'Invalid HandsOn RGB frame for {name}')
            obs[name] = rgb
        return obs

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
        assert self._lb is not None
        self._stop_trial(exit_override='interrupted')
        self.complete = False
        self._chunk = []
        self._chunks_sent = 0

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

        prepared = self._prepare_candidate(task.task_id, candidate, seed)
        if isinstance(prepared, CaseRejection):
            return prepared
        attempt, can_retry = prepared
        episode_dir = attempt / 'episode'
        cmd, env = self._build_command(task.task_id, seed, episode_dir)
        with self._trial_lock, (attempt / 'console.txt').open('w') as console:
            proc = subprocess.Popen(
                cmd,
                stdout=console,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            trial = _TrialBridge(task.task_id, episode_index, candidate, seed,
                                 attempt, can_retry, proc)
            self._trial = trial

        packet = self._wait_for_packet(trial)
        if isinstance(packet, EpisodeInterruption):
            return packet
        if packet is None:
            self._stop_trial()
            state = self._lb.attempt_state(attempt)
            if state == self._lb.SKIPPED:
                return CaseRejection(
                    dict(trial.info, task=task.task_id, reason=state))
            return self._interruption(trial, state)

        self._obs = self._parse_observation(packet)
        self.info = dict(trial.info, task_description=packet['prompt'])
        return self._obs, self.info.copy()

    def step(self,
             action: Any) -> StepResult | CaseRejection | EpisodeInterruption:
        """Buffer ``action_horizon`` commands and dispatch one chunk."""
        cmd = np.asarray(action)
        if cmd.dtype != np.float32 or cmd.shape != (
                52, ) or not np.isfinite(cmd).all():
            raise ValueError('Expected a finite float32 HandsOn action [52]')
        with self._trial_lock:
            trial = self._trial
        if trial is None:
            raise RuntimeError('step() called without an active HandsOn trial')

        self._chunk.append(cmd)
        if len(self._chunk) < self.action_horizon:
            return StepResult(self._obs, info=self.info, executed_steps=0)

        body = json.dumps({'actions': np.stack(self._chunk).tolist()}).encode()
        self._chunk.clear()
        with trial.cond:
            trial.last_reply = (self._chunks_sent, body)
            trial.cond.notify_all()
        self._chunks_sent += 1

        packet = self._wait_for_packet(trial)
        if isinstance(packet, EpisodeInterruption):
            return packet
        if packet is not None:
            if packet['prompt'] != self.info['task_description']:
                self._stop_trial(exit_override='protocol_error')
                raise ValueError('HandsOn prompt changed mid-episode')
            self._obs = self._parse_observation(packet)
            return StepResult(
                self._obs, info=self.info, executed_steps=self.action_horizon)

        code = self._stop_trial()
        if code != 0 or not self._lb.attempt_complete(trial.attempt):
            return self._interruption(trial, f'exit_code={code}')
        return self._completed_trial(trial)

    def _completed_trial(self, trial: _TrialBridge) -> StepResult:
        from PIL import Image

        episode_dir = trial.episode
        row = self._lb.collect_row(self.output_dir, self._plans[trial.task_id],
                                   trial.episode_index, trial.candidate)
        result = json.loads((episode_dir / 'RESULT.json').read_text())
        steps = result.get('steps')
        low = (self._chunks_sent - 1) * self.action_horizon
        high = self._chunks_sent * self.action_horizon
        if (not isinstance(steps, int) or isinstance(steps, bool)
                or not low < steps <= high
                or result.get('complete_evaluation_episode') is not True
                or result.get('counts_as_formal_trial') is not True
                or type(result.get('success')) is not bool):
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
        self.complete = True
        return StepResult(
            observation,
            reward=float(result['native_return']['reward']),
            terminated=not timeout,
            truncated=timeout,
            success=row['status'] == 'scored' and row['success'] is True,
            info=self.info,
            executed_steps=steps - low,
        )

    def finalize_episode(self, slot: int, *, success: bool,
                         termination_reason: str) -> dict[str, Any]:
        """Reap any interrupted child and handle native MP4 retention."""
        del success
        self._require_slot(slot)
        self._stop_trial(exit_override='interrupted')
        if termination_reason in ('case_rejected', 'interrupted'):
            return {}
        if not self.complete:
            raise RuntimeError('No validated HandsOn result: '
                               f"{self.info.get('native_output')}")
        episode_dir = Path(self.info['native_output'])
        videos = sorted((episode_dir / 'policy_000').glob('*.mp4'))
        if self.keep_videos:
            return {'video_paths': [str(p) for p in videos]}
        for video in videos:
            video.unlink()
        return {}

    def close(self) -> None:
        """Stop any running evaluator subprocess and shut down HTTP."""
        try:
            self._stop_trial(exit_override='interrupted')
        finally:
            self._resources.close()
            self._policy_args.clear()
