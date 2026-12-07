"""Unit tests for the unified HandsOn ``handson-eval-v1`` environment."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from fluxthemis.engines.runners.assignment import (EpisodeAssignment,
                                                   ExecutionPolicy)
from fluxthemis.engines.runners.episode import (build_episode_jobs,
                                                execute_assignment)
from fluxthemis.environments.sim import handson
from fluxthemis.model_clients.handson import (HandsOnFluxVLAPolicyClient,
                                              validate_action_chunk)
from fluxthemis.structures import (ActionChunk, CaseRejection,
                                   EpisodeInterruption, TaskSpec)
from fluxthemis.transports.zmq_protocol import decode_frame, encode_frame

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_fake_leaderboard(tasks=('t24_place_ball_in_bowl', )):
    """Build a lightweight ``handson.evaluation.leaderboard`` stub."""
    commit = 'a' * 40
    proto_hashes = {'evaluation/leaderboard.py': 'b' * 64}

    def public_seed(task, candidate):
        raw = hashlib.sha256(f'{task}:{int(candidate)}'.encode()).digest()
        return int.from_bytes(raw[:4], 'big') & 0x7FFFFFFF

    def manifest(track):
        assert track == 'multi_task'
        rows = []
        for name in tasks:
            suite = 'transfer' if name.startswith('eval_') else 'core'
            trials = 50 if suite == 'transfer' else 100
            rows.append({
                'protocol': 'handson-eval-v1',
                'track': 'multi_task',
                'task': name,
                'suite': suite,
                'trials': trials,
                'max_candidates': 2 * trials,
            })
        return rows

    def manifest_sha256(rows):
        text = '\n'.join(
            json.dumps(r, sort_keys=True, separators=(',', ':')) for r in rows)
        return hashlib.sha256(text.encode()).hexdigest()

    def trial_dir(run, task, candidate):
        return Path(run) / 'trials' / task / f'{int(candidate):03d}'

    def attempt_dirs(run, task, candidate):
        folder = trial_dir(run, task, candidate)
        if not folder.is_dir():
            return []
        return sorted(
            p for p in folder.glob('attempt_[0-9][0-9]') if p.is_dir())

    def attempt_complete(path):
        ep = Path(path) / 'episode'
        return (ep /
                'RESULT.json').is_file() and not (ep / 'ERROR.json').exists()

    def attempt_state(path):
        if attempt_complete(path):
            return 'complete'
        ep = Path(path) / 'episode'
        err_file = ep / 'ERROR.json'
        if err_file.is_file():
            err = json.loads(err_file.read_text()).get('error', '')
            if str(err).startswith('RecordingOriginStabilityError(') and not (
                    ep / 'RECORDING_ORIGIN.json').exists():
                return 'reset_rejected'
        return 'error'

    return SimpleNamespace(
        PROTOCOL='handson-eval-v1',
        PROTOCOL_FILE_SHA256=proto_hashes,
        SKIPPED='reset_rejected',
        protocol_file_hashes=lambda: dict(proto_hashes),
        identify_source=lambda: {
            'git_commit': commit,
            'git_dirty': False,
            'check': 'git',
            'mismatched': [],
        },
        evaluator_identity=lambda source=None: {
            'protocol': 'handson-eval-v1',
            'git_commit': commit,
            'git_dirty': False,
            'protocol_files': dict(proto_hashes),
        },
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        public_seed=public_seed,
        trial_dir=trial_dir,
        attempt_dirs=attempt_dirs,
        attempt_complete=attempt_complete,
        attempt_state=attempt_state,
    )


def _install_fake_handson(monkeypatch, tasks=('t24_place_ball_in_bowl', )):
    lb = _make_fake_leaderboard(tasks)

    def _prepare_run(output, plans, args, passthrough):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        identity = lb.evaluator_identity(lb.identify_source())
        suite_file = output / 'SUITE.json'
        suite_file.write_text(
            json.dumps({
                'schema': 'handson_suite_run_v2',
                'protocol': lb.PROTOCOL,
                'track': args.track,
                'manifest_sha256': lb.manifest_sha256(plans),
                'evaluator_args': list(passthrough),
                'evaluators': [identity],
            }))
        (output / 'MANIFEST.jsonl').write_text(''.join(
            json.dumps(p, sort_keys=True) + '\n' for p in plans))
        return identity, [identity]

    suite = SimpleNamespace(_prepare_run=_prepare_run)
    eval_pkg = SimpleNamespace(leaderboard=lb, suite=suite)
    monkeypatch.setitem(sys.modules, 'handson',
                        SimpleNamespace(evaluation=eval_pkg))
    monkeypatch.setitem(sys.modules, 'handson.evaluation', eval_pkg)
    monkeypatch.setitem(sys.modules, 'handson.evaluation.leaderboard', lb)
    monkeypatch.setitem(sys.modules, 'handson.evaluation.suite', suite)
    return lb


def _post_npz(url: str, **arrays: object) -> list[list[float]]:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    req = urllib.request.Request(
        url,
        data=buf.getvalue(),
        headers={'Content-Type': 'application/octet-stream'},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.load(resp)['actions']


def _parse_cli_args(cmd: list[str]) -> dict[str, str]:
    parsed = {}
    it = iter(cmd)
    for token in it:
        if token.startswith('--'):
            parsed[token] = next(it)
    return parsed


def test_handson_rollout_across_chunks_and_early_stop(monkeypatch, tmp_path):
    _install_fake_handson(monkeypatch, ('t24_place_ball_in_bowl', ))

    horizon = 16
    total_native_steps = 21  # 1 full chunk (16) + early stop after 5 steps
    frames = {
        role: np.zeros((480, 854 if role == 'main' else 848, 3), np.uint8)
        for role in handson.NATIVE_VIEWS
    }
    executed_actions: list[np.ndarray] = []

    def fake_popen(cmd, stdout, stderr, env, start_new_session):
        assert cmd[1:3] == ['-m', 'handson.evaluation']
        opts = _parse_cli_args(cmd)
        assert opts['--action-horizon'] == str(horizon)
        assert opts['--render-stride'] == str(horizon)
        output = Path(opts['--output'])
        url = opts['--policy-url']
        expected_meta = json.loads(Path(opts['--policy-metadata']).read_text())

        def child():
            with urllib.request.urlopen(url, timeout=5) as resp:
                probe = json.load(resp)
            assert all(probe[k] == v for k, v in expected_meta.items())
            output.mkdir(parents=True)
            (output / 'scene-cache').mkdir()
            (output / 'policy_000').mkdir()
            (output / 'policy_000' / 'main.mp4').write_bytes(b'mp4')
            state = np.zeros(52, np.float32)
            for req_idx in range(2):
                chunk = np.asarray(
                    _post_npz(
                        url,
                        state=state,
                        front=frames['main'],
                        wrist_left=frames['wrist_left'],
                        wrist_right=frames['wrist_right'],
                        prompt=np.asarray('Place the ball in the bowl.'),
                        request=np.asarray(req_idx),
                    ),
                    dtype=np.float32,
                )
                assert chunk.shape == (horizon, 52)
                for step_action in chunk:
                    executed_actions.append(step_action)
                    state = step_action.copy()
                    if len(executed_actions) == total_native_steps:
                        break
            (output / 'FINAL_STATE.json').write_text(
                json.dumps({'state': state.tolist()}))
            (output / 'RESULT.json').write_text(
                json.dumps({
                    'steps': total_native_steps,
                    'complete_evaluation_episode': True,
                    'counts_as_formal_trial': True,
                    'native_return': {
                        'reward': 1.0
                    },
                    'success': True,
                    'stop_reason': 'native_terminated',
                    'wall_seconds': 1.25,
                }))
            for role, img in frames.items():
                Image.fromarray(img).save(
                    output / f'frame_{total_native_steps:05d}_000_{role}.png')

        t = threading.Thread(target=child, daemon=True)
        t.start()
        return SimpleNamespace(
            pid=99999,
            poll=lambda: None if t.is_alive() else 0,
            wait=lambda timeout=None: (t.join(timeout), 0)[1],
        )

    monkeypatch.setattr(handson.subprocess, 'Popen', fake_popen)
    env = handson.HandsOnEnvironment(
        output_dir=tmp_path / 'native', action_horizon=horizon)
    env.configure_video_recording(True, None)
    env.setup()
    try:
        assert (tmp_path / 'native' / 'SUITE.json').is_file()
        assert (tmp_path / 'native' / 'MANIFEST.jsonl').is_file()
        spec, = env.tasks()
        job, = build_episode_jobs([spec], 1, 0, 'sess')
        client = SimpleNamespace(
            reset=lambda *a: None,
            set_episode_id=lambda *a: None,
            observe=lambda *a: None,
            predict_action=lambda obs, ctx: ActionChunk(
                np.full((horizon, 52), ctx['observation_id'] + 1, np.float32)),
        )
        results = []
        execute_assignment(
            env,
            [client],
            EpisodeAssignment([job]),
            max_episode_steps=1000,
            execute_horizon=horizon,
            stop_on_success=False,
            save_videos=True,
            on_episode_finished=lambda j, r: results.append(r),
            execution_policy=ExecutionPolicy.from_environment(env),
        )
        assert len(results) == 1
        res = results[0]
        assert res.success is True
        assert res.steps == 2 * horizon
        assert res.info['native_steps'] == total_native_steps
        assert len(res.info['video_paths']) == 1
        assert len(executed_actions) == total_native_steps
        attempt_dir = (
            tmp_path / 'native' / 'trials' / 't24_place_ball_in_bowl' / '000' /
            'attempt_00')
        assert json.loads(
            (attempt_dir / 'ATTEMPT.json').read_text())['exit_code'] == 0
        assert not (attempt_dir / 'episode' / 'scene-cache').exists()
    finally:
        env.close()


def test_handson_rejection_and_retry_outcomes(monkeypatch, tmp_path):
    _install_fake_handson(monkeypatch, ('t24_place_ball_in_bowl', ))

    outcomes = iter(['reject', 'crash', 'crash'])

    def fake_popen(cmd, stdout, stderr, env, start_new_session):
        opts = _parse_cli_args(cmd)
        output = Path(opts['--output'])
        mode = next(outcomes)
        output.mkdir(parents=True)
        if mode == 'reject':
            (output / 'ERROR.json').write_text(
                json.dumps(
                    {'error': "RecordingOriginStabilityError('unstable')"}))
            code = 1
        else:
            (output / 'ERROR.json').write_text(
                json.dumps({'error': 'RuntimeError("kit crash")'}))
            code = 134
        return SimpleNamespace(
            pid=88888,
            poll=lambda: code,
            wait=lambda timeout=None: code,
        )

    monkeypatch.setattr(handson.subprocess, 'Popen', fake_popen)
    env = handson.HandsOnEnvironment(
        output_dir=tmp_path / 'native', max_attempts=2)
    env.setup()
    try:
        spec, = env.tasks()
        rej = env.reset(spec, 0, environment_seed=0, environment_case_index=0)
        assert isinstance(rej, CaseRejection)
        rej_cached = env.reset(
            spec, 0, environment_seed=0, environment_case_index=0)
        assert isinstance(rej_cached, CaseRejection)

        intr = env.reset(spec, 0, environment_seed=0, environment_case_index=1)
        assert isinstance(intr, EpisodeInterruption)
        with pytest.raises(RuntimeError, match='failed after 2 attempts'):
            env.reset(spec, 0, environment_seed=0, environment_case_index=1)
    finally:
        env.close()


def test_dev_renders_per_view_and_gpu_routing(monkeypatch, tmp_path):
    _install_fake_handson(monkeypatch, handson.S1_TASKS)

    env = handson.HandsOnEnvironment(
        suite='s1',
        output_dir=tmp_path / 'dev',
        renders_per_view=3,
    )
    env.configure_simulator_device('2')
    env.setup()
    try:
        assert (tmp_path / 'dev' / 'DEV_SUITE.json').is_file()
        assert not (tmp_path / 'dev' / 'SUITE.json').exists()
        assert [t.task_id for t in env.tasks()] == list(handson.S1_TASKS)
        cmd, child_env = env._build_command('t24_place_ball_in_bowl', 42,
                                            tmp_path / 'ep')
        assert cmd[1:3] == ['-m', 'fluxthemis.environments.sim.handson']
        assert child_env[handson._RENDERER_GPU_ENV] == '2'
        assert child_env[handson._RENDERS_ENV] == '3'
    finally:
        env.close()

    official = handson.HandsOnEnvironment(
        output_dir=tmp_path / 'dev', renders_per_view=6)
    with pytest.raises(RuntimeError, match='non-official'):
        official.setup()

    contracts = SimpleNamespace(configure=lambda *a, **k: os.environ.pop(
        'HANDSON_ISAACSIM_RENDERER_GPU', None))
    with handson._preserve_renderer_gpu(contracts, '2'):
        contracts.configure('t24_place_ball_in_bowl')
        assert os.environ['HANDSON_ISAACSIM_RENDERER_GPU'] == '2'


@pytest.mark.parametrize('pose_format,width', [('world_eef52', 52),
                                               ('camera_eef58', 58)])
def test_handson_policy_client_contract(pose_format, width):
    with pytest.raises(ValueError, match='finite'):
        validate_action_chunk(np.zeros((16, 51), np.float32), execute_steps=16)
    with pytest.raises(ValueError, match='fewer than execute_steps'):
        validate_action_chunk(np.zeros((15, 52), np.float32), execute_steps=16)

    sent_frames = []

    class FakeZMQTransport:
        server_deployment_id = 'dep-0'
        request_timeout_s = 30.0

        def request(self, header, payload):
            sent_frames.append((header, payload))
            resp_header = {
                'type': 'predict_response',
                'request_id': 'r0',
                'status': 'ok',
            }
            resp_body = encode_frame({
                'actions':
                np.tile(decode_frame(payload)['state'], (16, 1)),
                'metadata': {},
            })
            return resp_header, resp_body

        def validate_response(self, header, request_id):
            pass

        def close(self):
            pass

    client = HandsOnFluxVLAPolicyClient(
        dict(
            image_keys=['front', 'wrist_left', 'wrist_right'],
            state_keys=['state'],
            unnorm_key='handson',
        ),
        execute_steps=16,
        pose_format=pose_format,
    )
    client.transport = FakeZMQTransport()
    client.reset(TaskSpec('t24_place_ball_in_bowl'), 0, 7)
    client.set_episode_id('ep-0')
    obs = {
        'front': np.zeros((480, 854, 3), np.uint8),
        'wrist_left': np.zeros((480, 848, 3), np.uint8),
        'wrist_right': np.zeros((480, 848, 3), np.uint8),
        'state': np.linspace(-0.8, 0.8, 52, dtype=np.float32),
    }
    chunk = client.predict_action(obs, {
        'observation_id': 0,
        'task_description': 'pick ball'
    })
    measured = obs['state']
    wire = decode_frame(sent_frames[0][1])['state']
    assert wire.shape == (width, )
    if width == 58:
        np.testing.assert_array_equal(wire[9:29], measured[32:52])
        np.testing.assert_array_equal(wire[38:58], measured[6:26])
        assert not np.allclose(wire[:3], measured[26:29])
    assert chunk.actions.shape == (16, 52)
    np.testing.assert_allclose(
        chunk.actions, np.tile(measured, (16, 1)), rtol=0, atol=3e-7)
    assert decode_frame(sent_frames[0][1])['execute_steps'] == 16
    with pytest.raises(ValueError, match='must execute 16 actions'):
        client.predict_action(obs, {
            'observation_id': 8,
            'task_description': 'pick ball'
        })


def test_handson_remote_config_modes(monkeypatch):
    monkeypatch.setenv('HANDSON_PYTHON', sys.executable)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))
    try:
        from evaluation.config import load_config
    finally:
        sys.path.pop(0)
    remote = REPO_ROOT / 'configs' / 'handson' / 'remote.yaml'

    smoke = load_config(remote, mode='smoke')
    assert smoke['config'].themis.evaluation.task_ids == [
        't24_place_ball_in_bowl'
    ]
    assert smoke['config'].themis.evaluation.episodes_per_task == 1

    full = load_config(remote, mode='full')
    ev = full['config'].themis.evaluation
    assert ev.task_ids is None
    assert ev.episodes_per_task == 100
    assert len(ev.episodes_per_task_overrides) == 16
    assert set(ev.episodes_per_task_overrides.values()) == {50}

    s1 = load_config(
        remote,
        mode='full',
        overrides={
            'cfg_options': {
                'themis.evaluation.episodes_per_task': 20,
                'themis.evaluation.environment.suite': 's1',
                'themis.evaluation.environment.renders_per_view': 3,
            }
        },
    )
    assert s1['config'].themis.evaluation.episodes_per_task == 20
    assert s1['config'].themis.evaluation.environment.suite == 's1'
    assert s1['config'].themis.evaluation.environment.renders_per_view == 3


def test_preflight_denoiser_and_import_isolation(tmp_path):
    package = tmp_path / 'handson'
    package.mkdir()
    (package / '__init__.py'
     ).write_text('raise SystemExit("loaded fixture HandsOn package")\n')
    script = REPO_ROOT / 'scripts' / 'preflight' / 'handson.py'
    result = subprocess.run([sys.executable, str(script)],
                            env=dict(os.environ, PYTHONPATH=str(tmp_path)),
                            cwd=tmp_path,
                            capture_output=True,
                            text=True)
    assert result.stderr.strip() == 'loaded fixture HandsOn package'

    sys.path.insert(0, str(REPO_ROOT / 'scripts'))
    try:
        from preflight.handson import check_denoiser
    finally:
        sys.path.pop(0)
    weights = tmp_path / 'nvoptix.bin'
    with pytest.raises(RuntimeError, match='OptiX denoiser'):
        check_denoiser(weights)
    weights.write_bytes(b'weights')
    assert check_denoiser(weights) == str(weights)


def test_allow_dirty_evaluator_with_modified_checkout(monkeypatch, tmp_path):
    lb = _install_fake_handson(monkeypatch)
    lb.identify_source = lambda: {
        'git_commit': 'deadbeef',
        'git_dirty': True,
        'check': 'git',
        'mismatched': ['handson/evaluation/cameras.py'],
    }
    env = handson.HandsOnEnvironment(
        suite='s1',
        output_dir=tmp_path / 'dirty_dev',
        action_horizon=16,
        renders_per_view=3,
        allow_dirty_evaluator=True,
    )
    env.setup()
    try:
        assert (tmp_path / 'dirty_dev' / 'DEV_SUITE.json').is_file()
    finally:
        env.close()
