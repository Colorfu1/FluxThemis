"""Unit tests for the unified HandsOn ``handson-eval-v1`` environment."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mmengine import Config
from PIL import Image

from fluxthemis.engines.runners.assignment import (EpisodeAssignment,
                                                   ExecutionPolicy)
from fluxthemis.engines.runners.episode import (build_episode_jobs,
                                                execute_assignment)
from fluxthemis.engines.utils import build_policy_client_from_cfg
from fluxthemis.environments.sim import handson
from fluxthemis.evaluators import HandsOnSuccessRateEvaluator
from fluxthemis.model_clients.handson import HandsOnFluxVLAPolicyClient
from fluxthemis.structures import (CaseRejection, EpisodeInterruption,
                                   EpisodeResult, TaskSpec)
from fluxthemis.transports.zmq_protocol import (decode_frame, decode_header,
                                                encode_frame)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _install_fake_handson(monkeypatch, tasks=('t24_place_ball_in_bowl', )):
    """Supply the native suite calls exercised by the adapter."""
    plans = [
        dict(
            task=task,
            suite='transfer' if task.startswith('eval_') else 'core',
            trials=100,
            max_candidates=200) for task in tasks
    ]

    def trial_dir(run, task, candidate):
        return run / 'trials' / task / f'{candidate:03d}'

    def attempt_dirs(run, task, candidate):
        return sorted(trial_dir(run, task, candidate).glob('attempt_*'))

    def attempt_state(attempt):
        episode = attempt / 'episode'
        if (episode / 'RESULT.json').is_file():
            return 'complete'
        error = episode / 'ERROR.json'
        message = error.read_text() if error.is_file() else ''
        if 'RecordingOriginStabilityError' in message:
            return 'reset_rejected'
        return 'error'

    identity = dict(git_commit='fixture')
    lb = SimpleNamespace(
        PROTOCOL='handson-eval-v1',
        SKIPPED='reset_rejected',
        evaluator_identity=Mock(return_value=identity),
        manifest=Mock(return_value=plans),
        public_seed=lambda task, candidate: 1000 + candidate,
        trial_dir=trial_dir,
        attempt_dirs=attempt_dirs,
        attempt_state=attempt_state,
        attempt_complete=lambda attempt: attempt_state(attempt) == 'complete',
        collect_row=Mock(return_value=dict(status='scored', success=True)),
        score=Mock(),
    )

    def prepare_run(output, manifest, args, evaluator_args):
        assert manifest == plans and args.track == 'multi_task'
        (output / 'SUITE.json').touch()
        (output / 'MANIFEST.jsonl').touch()
        return identity, [identity]

    suite = SimpleNamespace(_prepare_run=prepare_run)
    evaluation = SimpleNamespace(leaderboard=lb, suite=suite)
    monkeypatch.setitem(sys.modules, 'handson',
                        SimpleNamespace(evaluation=evaluation))
    monkeypatch.setitem(sys.modules, 'handson.evaluation', evaluation)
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


def _stub_model_response(monkeypatch, client, predict):

    def request(header, payload):
        response = dict(
            type='predict_response',
            ok=True,
            request_id=decode_header(header)['request_id'])
        return response, encode_frame(
            dict(actions=predict(decode_frame(payload))))

    monkeypatch.setattr(client.transport, '_server_deployment_id', 'dep-0')
    monkeypatch.setattr(client.transport, 'request', request)


def _parse_cli_args(cmd: list[str]) -> dict[str, str]:
    parsed = {}
    it = iter(cmd)
    for token in it:
        if token.startswith('--'):
            parsed[token] = next(it)
    return parsed


@pytest.mark.parametrize('receipt_error',
                         [None, 'wrong seed', 'not a formal trial'])
def test_handson_rollout_across_chunks_and_early_stop(monkeypatch, tmp_path,
                                                      receipt_error):
    lb = _install_fake_handson(monkeypatch)
    if receipt_error:
        lb.collect_row.return_value = dict(
            status='invalid', success=None, reason=receipt_error)
    cfg = Config.fromfile(REPO_ROOT / 'configs/handson/openwam.py').themis
    horizon = cfg.evaluation.environment.action_horizon
    total_native_steps = 21  # 1 full chunk (16) + early stop after 5 steps
    frames = {
        role: np.zeros((480, 854 if role == 'main' else 848, 3), np.uint8)
        for role in handson.NATIVE_VIEWS
    }
    executed_actions: list[np.ndarray] = []

    def fake_popen(cmd, stdout, stderr, env, start_new_session):
        assert cmd[1:3] == ['-m', 'handson.evaluation']
        opts = _parse_cli_args(cmd)
        assert opts['--seed'] == str(
            lb.public_seed('t24_place_ball_in_bowl', 0))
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
                packet = dict(
                    state=state,
                    front=frames['main'],
                    wrist_left=frames['wrist_left'],
                    wrist_right=frames['wrist_right'],
                    prompt=np.asarray('Place the ball in the bowl.'),
                    request=np.asarray(req_idx))
                # A native HTTP retry must receive the same chunk.
                with ThreadPoolExecutor(max_workers=2) as pool:
                    requests = [
                        pool.submit(_post_npz, url, **packet)
                        for _ in range(2 if req_idx == 0 else 1)
                    ]
                    replies = [req.result() for req in requests]
                assert replies[0] == replies[-1]
                chunk = np.asarray(replies[0], dtype=np.float32)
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
                    'counts_as_formal_trial': receipt_error
                    != 'not a formal trial',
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

    monkeypatch.setattr(
        handson, 'subprocess',
        SimpleNamespace(
            Popen=fake_popen,
            STDOUT=subprocess.STDOUT,
            TimeoutExpired=subprocess.TimeoutExpired))
    env = handson.HandsOnEnvironment(
        output_dir=tmp_path / 'native', action_horizon=horizon)
    env.configure_video_recording(True, None)
    env.setup()
    try:
        assert (tmp_path / 'native' / 'SUITE.json').is_file()
        assert (tmp_path / 'native' / 'MANIFEST.jsonl').is_file()
        spec, = env.tasks()
        job, = build_episode_jobs([spec], 1, 0, 'sess')
        client = build_policy_client_from_cfg(
            cfg.evaluation.policy_client,
            default_args=dict(transport=cfg.transport))
        predictions = []

        def predict(packet):
            assert set(packet) == {
                'front', 'wrist_left', 'wrist_right', 'state',
                'task_description'
            }
            state = packet['state']
            assert state.shape == (58, ) and state.dtype == np.float32
            actions = np.tile(state, (32, 1))
            # Move the left wrist along camera X. Encode timestep and replan
            # in each hand's first finger to check the executed prefix.
            actions[:, 0] += 0.01
            marker = (1 + len(predictions) * 32 + np.arange(32)) * 0.01
            predictions.append(marker)
            actions[:, 9] = marker
            actions[:, 38] = -marker
            return actions

        _stub_model_response(monkeypatch, client, predict)
        results = []
        execute_assignment(
            env,
            [client],
            EpisodeAssignment([job]),
            max_episode_steps=1000,
            execute_horizon=cfg.evaluation.execute_horizon,
            stop_on_success=False,
            save_videos=True,
            on_episode_finished=lambda j, r: results.append(r),
            execution_policy=ExecutionPolicy.from_environment(env),
        )
        assert len(results) == 1
        res = results[0]
        assert res.success is (receipt_error is None)
        if receipt_error:
            assert res.info['native_trial_status'] == 'invalid'
            assert res.info['native_trial_reason'] == receipt_error
        assert res.steps == total_native_steps
        assert res.model_calls == 2
        assert res.info['native_steps'] == total_native_steps
        assert len(res.info['video_paths']) == 1
        assert len(executed_actions) == total_native_steps
        assert len(predictions) == 2
        expected = np.r_[predictions[0][:16], predictions[1][:5]]
        native = np.stack(executed_actions)
        np.testing.assert_allclose(native[:, 32], expected)
        np.testing.assert_allclose(native[:, 6], -expected)
        np.testing.assert_allclose(
            native[0, 26:29], [-0.00014220, -0.00999899, 0.00000627],
            atol=1e-7)
        np.testing.assert_allclose(native[0, :3], 0, atol=1e-7)
        attempt_dir = (
            tmp_path / 'native' / 'trials' / 't24_place_ball_in_bowl' / '000' /
            'attempt_00')
        assert json.loads(
            (attempt_dir / 'ATTEMPT.json').read_text())['exit_code'] == 0
        assert not (attempt_dir / 'episode' / 'scene-cache').exists()
    finally:
        env.close()


@pytest.mark.parametrize('failure,message,exit_code', [
    ('crash', 'failed after 2 attempts', 134),
    ('timeout', 'stalled', 'timeout'),
])
def test_handson_rejection_and_retry_outcomes(monkeypatch, tmp_path, failure,
                                              message, exit_code):
    lb = _install_fake_handson(monkeypatch)

    outcomes = iter(['reject', failure, failure])
    popen = subprocess.Popen

    def fake_popen(cmd, stdout, stderr, env, start_new_session):
        opts = _parse_cli_args(cmd)
        output = Path(opts['--output'])
        mode = next(outcomes)
        if mode == 'timeout':
            return popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                         stdout=stdout,
                         stderr=stderr,
                         env=env,
                         start_new_session=start_new_session)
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
        output_dir=tmp_path / 'native', max_attempts=2, native_timeout_s=0.1)
    env.setup()
    try:
        spec, = env.tasks()
        rej = env.reset(spec, 0, environment_seed=0, environment_case_index=0)
        assert isinstance(rej, CaseRejection)
        rej_cached = env.reset(
            spec, 0, environment_seed=0, environment_case_index=0)
        assert isinstance(rej_cached, CaseRejection)

        # Native retry budgets are per evaluator revision. An older failure
        # and an interrupted attempt leave both current attempts available.
        root = lb.trial_dir(env.output_dir, spec.task_id, 1)
        current = lb.evaluator_identity()['git_commit']
        for index, (commit, code) in enumerate([('older', 134),
                                                (current, 'interrupted')]):
            old = root / f'attempt_{index:02d}'
            old.mkdir(parents=True)
            (old / 'ATTEMPT.json').write_text(
                json.dumps(dict(evaluator_commit=commit, exit_code=code)))
        intr = env.reset(spec, 0, environment_seed=0, environment_case_index=1)
        assert isinstance(intr, EpisodeInterruption)
        with pytest.raises(RuntimeError, match=message):
            env.reset(spec, 0, environment_seed=0, environment_case_index=1)
        last = lb.attempt_dirs(env.output_dir, spec.task_id, 1)[-1]
        code = json.loads((last / 'ATTEMPT.json').read_text())['exit_code']
        assert code == exit_code
    finally:
        env.close()


def test_dev_renders_per_view_and_gpu_routing(monkeypatch, tmp_path):
    lb = _install_fake_handson(monkeypatch, (*handson.S1_TASKS, 'other'))
    lb.evaluator_identity.return_value = dict(git_dirty=True, git_commit=None)

    env = handson.HandsOnEnvironment(
        suite='s1',
        output_dir=tmp_path / 'dev',
        renders_per_view=3,
        allow_dirty_evaluator=True,
    )
    env.configure_simulator_device('2')
    env.setup()
    try:
        assert (tmp_path / 'dev' / 'DEV_SUITE.json').is_file()
        assert not (tmp_path / 'dev' / 'SUITE.json').exists()
        assert [t.task_id for t in env.tasks()] == list(handson.S1_TASKS)
        assert env.validate_layouts(20) == dict.fromkeys(handson.S1_TASKS, 200)
        with pytest.raises(ValueError, match='exceeding planned'):
            env.validate_layouts(101)
        lb.manifest.assert_called_once_with('multi_task')
        cmd, child_env = env._build_command('t24_place_ball_in_bowl', 42,
                                            tmp_path / 'ep')
        # Exercise the actual -m supervisor and nested worker entry points.
        package = tmp_path / 'handson' / 'evaluation'
        package.mkdir(parents=True)
        (package.parent / '__init__.py').touch()
        (package / '__init__.py').touch()
        (package / 'task_contracts.py').write_text(
            dedent("""\
            import os
            def configure():
                os.environ.pop('HANDSON_ISAACSIM_RENDERER_GPU', None)
            """))
        (package / 'cameras.py').write_text(
            dedent("""\
            def capture_split_views(capture_one):
                return capture_one()
            def probe():
                return capture_split_views(lambda: list(range(6)))
            def write_new(path, payload):
                return payload
            """))
        (package / 'cli.py').write_text(
            dedent("""\
            import json, os, subprocess, sys
            from . import cameras, task_contracts
            def main():
                if '--worker' not in sys.argv:
                    cmd = [sys.executable, '-m', 'handson.evaluation']
                    child = subprocess.Popen(cmd + sys.argv[1:] + ['--worker'])
                    raise SystemExit(child.wait())
                task_contracts.configure()
                payload = dict(renders_per_view=6)
                receipt = cameras.write_new('camera_000.json', payload)
                gpu = os.environ['HANDSON_ISAACSIM_RENDERER_GPU']
                print(json.dumps([gpu, cameras.probe(),
                                  receipt['renders_per_view']]))
            """))
        child_env['PYTHONPATH'] = str(tmp_path)
        proc = subprocess.run(
            cmd,
            env=child_env,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=30)
        assert json.loads(proc.stdout) == ['2', [0, 1, 2], 3]
    finally:
        env.close()

    official = handson.HandsOnEnvironment(
        output_dir=tmp_path / 'dev', renders_per_view=6)
    with pytest.raises(RuntimeError, match='DEV_SUITE.json'):
        official.setup()


def test_handson_policy_client_contract(monkeypatch):
    packets = []

    def predict(packet):
        packets.append(packet)
        return np.tile(packet['state'], (32, 1))

    transport = dict(
        image_keys=['front', 'wrist_left', 'wrist_right'],
        state_keys=['state'],
        unnorm_key='handson')
    with pytest.raises(ValueError, match='requires camera_eef58'):
        HandsOnFluxVLAPolicyClient(transport, pose_format='world_eef52')
    client = HandsOnFluxVLAPolicyClient(transport)
    _stub_model_response(monkeypatch, client, predict)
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
    wire = packets[0]['state']
    assert wire.shape == (58, )
    np.testing.assert_array_equal(wire[9:29], measured[32:52])
    np.testing.assert_array_equal(wire[38:58], measured[6:26])
    assert not np.allclose(wire[:3], measured[26:29])
    assert chunk.actions.shape == (32, 52)
    np.testing.assert_allclose(
        chunk.actions, np.tile(measured, (32, 1)), rtol=0, atol=3e-7)
    assert 'execute_steps' not in packets[0]
    with pytest.raises(ValueError, match='must execute 16 actions'):
        client.predict_action(obs, {
            'observation_id': 8,
            'task_description': 'pick ball'
        })

    for shape, message in [((32, 52), 'ending in 58'),
                           ((32, 80), 'ending in 58'),
                           ((15, 58), 'fewer than')]:
        client.reset(TaskSpec('t24_place_ball_in_bowl'), 0, 7)
        _stub_model_response(monkeypatch, client,
                             lambda packet: np.zeros(shape, np.float32))
        with pytest.raises(ValueError, match=message):
            client.predict_action(
                obs, dict(observation_id=0, task_description='pick ball'))

    # A finite world position can overflow float32 in the rotated frame.
    client.reset(TaskSpec('t24_place_ball_in_bowl'), 0, 7)
    _stub_model_response(monkeypatch, client, predict)
    obs['state'][:3] = np.finfo(np.float32).max
    with pytest.raises(ValueError, match='float32 range'):
        client.predict_action(
            obs, dict(observation_id=0, task_description='pick ball'))
    assert len(packets) == 1


def test_handson_scoring_passes_the_selected_trial_plan(monkeypatch):
    lb = _install_fake_handson(monkeypatch, ('t01', 'eval_gen01', 't02'))

    def score(rows, track):
        assert track == 'multi_task'
        assert [(r['task'], r['suite'], r['status'], r['success'])
                for r in rows] == [
                    ('t01', 'core', 'scored', True),
                    ('t01', 'core', 'missing', None),
                    ('eval_gen01', 'transfer', 'invalid', False),
                    ('t02', 'core', 'missing', None),
                ]
        return dict(
            overall=dict(rate=0.166667, percent=16.67),
            suites=dict(core=dict(percent=25.0), transfer=dict(percent=0.0)),
            tasks=[
                dict(task='t01', rate=0.5),
                dict(task='eval_gen01', rate=0.0),
                dict(task='t02', rate=0.0)
            ])

    lb.score = score
    quotas = dict(t01=2, eval_gen01=1, t02=1)
    evaluator = HandsOnSuccessRateEvaluator()
    evaluator.on_run_plan([TaskSpec(name) for name in quotas], quotas)
    for task, status in [('t01', 'scored'), ('eval_gen01', 'invalid')]:
        evaluator.on_episode_end(
            EpisodeResult(
                task_id=task,
                episode_index=0,
                policy_seed=1,
                environment_seed=1,
                environment_case_index=2,
                success=status == 'scored',
                episode_return=0,
                steps=21,
                duration_s=1,
                termination_reason='terminated',
                model_calls=2,
                info=dict(native_trial_status=status)))
    metrics = evaluator.summarize()
    assert metrics['overall']['episodes'] == 2
    assert metrics['overall']['successes'] == 1
    assert metrics['overall']['success_rate'] == 0.166667
    assert metrics['tasks']['t01']['success_rate'] == 0.5
    assert metrics['tasks']['t02']['episodes'] == 0
    assert metrics['handson']['suites']['core']['percent'] == 25.0


def test_handson_remote_config_modes(monkeypatch):
    monkeypatch.setenv('HANDSON_PYTHON', sys.executable)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.syspath_prepend(str(REPO_ROOT / 'scripts'))
    from evaluation.config import load_config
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
    assert ev.evaluator.type == 'HandsOnSuccessRateEvaluator'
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


def test_preflight_denoiser_and_import_isolation(tmp_path, monkeypatch):
    package = tmp_path / 'handson'
    package.mkdir()
    (package / '__init__.py'
     ).write_text('raise SystemExit("loaded fixture HandsOn package")\n')
    # Run the installer's preflight with an existing checkout and a pip stub.
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    (tmp_path / 'pip.py').touch()
    scripts = REPO_ROOT / 'scripts'
    result = subprocess.run(
        ['bash', str(scripts / 'install_handson.sh')],
        env=dict(
            os.environ,
            HANDSON_ROOT=str(checkout),
            HANDSON_PYTHON=sys.executable,
            PYTHONPATH=os.pathsep.join(map(str, (tmp_path, REPO_ROOT)))),
        cwd=tmp_path,
        capture_output=True,
        text=True)
    assert result.stderr.strip() == 'loaded fixture HandsOn package'

    monkeypatch.syspath_prepend(str(scripts))
    from preflight.handson import check_denoiser
    weights = tmp_path / 'nvoptix.bin'
    with pytest.raises(RuntimeError, match='OptiX denoiser'):
        check_denoiser(weights)
    weights.write_bytes(b'weights')
    assert check_denoiser(weights) == str(weights)
