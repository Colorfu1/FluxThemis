"""Evaluate PEAR's published pickup and alignment cases in its native env."""

from __future__ import annotations

import itertools
import json
import os
import pickle
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

import numpy as np

from fluxthemis.engines.utils import ENVIRONMENTS
from fluxthemis.structures import EpisodeInterruption, StepResult, TaskSpec

from ..base import SingleEnvironmentAdapter


def manifest_path():
    return files('pear.envs.robodojo').joinpath(
        'configs/pickup_align_all.json')


def _values(value):
    if not isinstance(value, str):
        return value
    ids = []
    for part in value.split(','):
        first, _, last = part.partition('-')
        ids.extend(range(int(first), int(last or first) + 1))
    return ids


def _load_cases():
    manifest = json.loads(manifest_path().read_text())
    cases = {}
    for group in manifest['env']:
        for values in itertools.product(*map(_values, group.values())):
            case = dict(zip(group, values))
            cases.setdefault(case['task_name'], []).append(case)
    return cases


@ENVIRONMENTS.register_module()
class PearEnvironment(SingleEnvironmentAdapter):
    """One PEAR decision per step, one isolated Isaac process per layout."""

    image_keys = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')

    def __init__(self, robodojo_root=None):
        self.cases = _load_cases()
        root = robodojo_root or os.environ.get('ROBODOJO_ROOT')
        if not root:
            raise ValueError('PEAR requires robodojo_root or ROBODOJO_ROOT')
        self.root = Path(root).resolve()
        self.device = '0'
        self.layout_ids = {}
        self.process = self.cache = self.case = self.frame = None

    def tasks(self):
        return [
            TaskSpec(
                task,
                metadata=dict(
                    benchmark='pear',
                    suite='pickup_align_all',
                    environment_seeds=[row['random_seed'] for row in rows]))
            for task, rows in self.cases.items()
        ]

    def _check_case_layout(self, case):
        directory = (
            self.root / 'Assets/Eval_Layout/RoboDojo' / case['config_name'] /
            str(case['layout_set']))
        task = case['task_name']
        key = (directory, task)
        if key not in self.layout_ids:
            suffixes = [
                p.stem.removeprefix(task + '_')
                for p in directory.glob(task + '_*.json') if p.is_file()
            ]
            self.layout_ids[key] = sorted(
                int(s) for s in suffixes if s.isdecimal())
        # SeedManager indexes the numerically sorted files. Missing an
        # earlier (even skipped) layout silently shifts the chosen scene.
        end = case['layout_id'] + 1
        if self.layout_ids[key][:end] != list(range(end)):
            raise FileNotFoundError(
                f'PEAR requires ordered {task} layouts 0..{end - 1} '
                f'in {directory}')

    def validate_layouts(self,
                         episodes_per_task,
                         overrides=None,
                         task_ids=None):
        if isinstance(task_ids, str):
            task_ids = [task.strip() for task in task_ids.split(',')]
        counts = {}
        for task in task_ids or self.cases:
            rows = self.cases[task]
            required = (overrides or {}).get(task, episodes_per_task)
            if required > len(rows):
                raise ValueError(f'{task} has only {len(rows)} PEAR cases')
            for case in rows[:required]:
                self._check_case_layout(case)
            counts[task] = required
        return counts

    def configure_simulator_device(self, device_id):
        self.device = str(device_id)

    def setup(self):
        from pear.envs.robodojo.env import RoboDojoEnv
        from pear.sim.process import SimulatorProcess
        self.native = RoboDojoEnv
        # Keep Kit teardown in a child process. Its app.close() can exit the
        # interpreter. Each simulator worker owns its portable cache.
        cache_root = Path(
            os.environ.get('XDG_CACHE_HOME',
                           Path.home() / '.cache')) / 'fluxthemis-pear'
        cache_root.mkdir(parents=True, exist_ok=True)
        self.cache = tempfile.TemporaryDirectory(dir=cache_root)
        app = Path(self.cache.name)
        log_root = Path('work_dirs/pear_sim_logs').resolve()
        log_root.mkdir(parents=True, exist_ok=True)
        logs = Path(tempfile.mkdtemp(dir=log_root))
        gpu = self.device
        if not gpu.isdecimal():
            from pear.envs.robodojo.apps import RoboDojoApps
            gpu = next(
                str(i) for i, uuid in RoboDojoApps.gpu_uuids().items()
                if uuid == self.device)
        kit_args = (
            f' --portable --portable-root {app}'
            ' --/renderer/multiGpu/enabled=false'
            f' --/renderer/activeGpu={gpu} --/physics/cudaDevice=0'
            ' --/plugins/carb.tasking.plugin/suppressTaskException=false'
            ' --enable isaacsim.replicator.behavior'
            ' --enable isaacsim.sensors.camera')
        if os.environ.get('ROBODOJO_KIT_EXTS_DIR'):
            kit_args += (' --ext-folder ' +
                         os.environ['ROBODOJO_KIT_EXTS_DIR'] +
                         ' --/app/extensions/registryEnabled=false')
        self.process = SimulatorProcess(
            'isaac', self.native, sys.executable, [
                '--repo-root',
                str(self.root), '--headless', '--device', 'cpu',
                '--enable_cameras', '--kit_args', kit_args
            ], dict(os.environ, CUDA_VISIBLE_DEVICES=self.device), self.root,
            logs)

    def _call(self, request, timeout):
        try:
            reply = pickle.loads(self.process.call(request, timeout))
        except (EOFError, OSError, TimeoutError) as exc:
            # PEAR signals a lost/unstable reset by closing the pipe. Retry
            # this manifest row, including its layout set and random seed.
            return EpisodeInterruption(
                dict(
                    pear_case=self.case,
                    error=type(exc).__name__,
                    log=str(self.process.log_path)))
        if 'error' in reply:
            raise RuntimeError(
                f'PEAR {request["op"]} failed: {reply["error"]}')
        return reply

    def reset(self, task, episode_index, *, environment_seed,
              environment_case_index):
        index = (
            episode_index
            if environment_case_index is None else environment_case_index)
        rows = self.cases[task.task_id]
        if not 0 <= index < len(rows):
            raise ValueError(f'No PEAR case {task.task_id}[{index}]')
        self._close_episode()
        self.case = rows[index]
        self._check_case_layout(self.case)
        self.process.start()
        if not self.process.wait_ready(self.native.START_TIMEOUT_S):
            raise RuntimeError(
                f'PEAR Isaac startup failed: {self.process.log_path}')
        result = self._call(
            dict(op='open', env_args=self.case), self.native.OPEN_TIMEOUT_S)
        if isinstance(result, EpisodeInterruption):
            return result
        return self._observation(result), dict(pear_case=self.case)

    def _observation(self, result):
        if result['done']:
            return None
        observation = {
            key: np.asarray(image)
            for key, image in zip(
                self.image_keys, result['images'], strict=True)
        }
        self.frame = observation[self.image_keys[0]]
        observation['pear_state'] = np.array([
            result['state'][part][key]
            for part, keys in self.native.SCHEMA.items() for key in keys
        ])
        observation['task_description'] = result['instruction']
        return observation

    def step(self, action):
        values = np.asarray(action)
        if values.shape != (14, ) or not np.isfinite(values).all():
            raise ValueError('Expected 14 finite PEAR delta quantities')
        it = iter(values)
        command = {
            part: {
                key: float(next(it))
                for key in keys
            }
            for part, keys in self.native.SCHEMA.items()
        }
        result = self._call(
            dict(op='step', action=command), self.native.STEP_TIMEOUT_S)
        if isinstance(result, EpisodeInterruption):
            return result
        reason = result['env_end_reason']
        reward, = result['rewards']
        return StepResult(
            observation=self._observation(result),
            reward=reward,
            success=result['done'] and reason == 'success',
            terminated=result['done'] and reason != 'time_limit',
            truncated=reason == 'time_limit',
            info=dict(
                pear_case=self.case,
                env_end_reason=reason,
                outcome=result['outcome']))

    def _render(self):
        return self.frame

    def _close_episode(self):
        self.frame = None
        if (self.process is not None and self.process.conn is not None
                and not self.process.conn.closed):
            self.process.close()
            self.process.wait_or_kill(10)

    def finalize_episode(self, slot, *, success, termination_reason):
        self._require_slot(slot)
        self._close_episode()
        return {}

    def close(self):
        self._close_episode()
        if self.cache is not None:
            self.cache.cleanup()
            self.cache = None
