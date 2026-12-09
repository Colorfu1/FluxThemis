"""Unit tests for the unified HandsOn ``handson-eval-v1`` environment."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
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
from fluxthemis.engines.utils import (build_environment_from_cfg,
                                      build_policy_client_from_cfg)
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
        return sorted(
            trial_dir(run, task, candidate).glob('attempt_[0-9][0-9]'))

    def attempt_state(attempt):
        episode = attempt / 'episode'
        if (episode / 'RESULT.json').is_file():
            return 'complete'
        error = episode / 'ERROR.json'
        message = error.read_text() if error.is_file() else ''
        if 'RecordingOriginStabilityError(' in message:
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
        collect_row=Mock(
            return_value=dict(
                status='scored', success=True, scored_attempt='attempt_00')),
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


def _native_rollout():
    """Exchange two action chunks in a separate process."""
    opts = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    assert opts['--task'] == 't24_place_ball_in_bowl'
    assert opts['--seed'] == '1000'
    for flag in ('--action-horizon', '--render-stride', '--history-stride'):
        assert opts[flag] == '16'
    output = Path(opts['--output'])
    url = opts['--policy-url']
    with urllib.request.urlopen(url, timeout=5) as response:
        assert json.load(response) == json.loads(
            Path(opts['--policy-metadata']).read_text())
    output.mkdir(parents=True)
    converted = output / 'scene-cache' / 'converted'
    converted.mkdir(parents=True)
    (converted / 'scene.usd').write_bytes(b'fixture')
    (output / 'policy_000').mkdir()
    (output / 'policy_000' / 'main.mp4').write_bytes(b'mp4')
    images = {
        name: np.zeros((480, 854 if name == 'front' else 848, 3), np.uint8)
        for name in handson.VIEWS
    }
    state = np.zeros(52, np.float32)
    executed = []
    for index, steps in enumerate((16, 5)):
        packet = dict(
            state=state,
            **images,
            prompt='Place the ball in the bowl.',
            request=index)
        # Retry the first POST while the policy is still choosing its actions.
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [
                pool.submit(_post_npz, url, **packet)
                for _ in range(2 if index == 0 else 1)
            ]
            replies = [request.result() for request in requests]
        assert replies[0] == replies[-1]
        chunk = np.asarray(replies[0], dtype=np.float32)
        assert chunk.shape == (16, 52)
        executed.extend(chunk[:steps])
        state = executed[-1]
    np.save(output / 'executed.npy', executed)
    (output / 'FINAL_STATE.json').write_text(
        json.dumps(dict(state=state.tolist())))
    (output / 'RESULT.json').write_text(
        json.dumps(
            dict(
                steps=len(executed),
                native_return=dict(reward=1.0),
                stop_reason='native_terminated',
                wall_seconds=1.25)))
    for role, name in zip(handson.NATIVE_VIEWS, handson.VIEWS):
        Image.fromarray(images[name]).save(output /
                                           f'frame_00021_000_{role}.png')


@pytest.fixture
def rollout_environment(monkeypatch, tmp_path):
    lb = _install_fake_handson(monkeypatch)
    cfg = Config.fromfile(REPO_ROOT / 'configs/handson/openwam.py').themis
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(handson, '_NATIVE_MODULE',
                        'test.test_environments.test_handson')
    env = build_environment_from_cfg(
        cfg.evaluation.environment,
        default_args=dict(output_dir=tmp_path / 'native', native_timeout_s=15))
    env.configure_video_recording(True, None)
    env.setup()
    try:
        yield env, cfg, lb
    finally:
        env.close()


@pytest.mark.parametrize('receipt_error', [None, 'wrong seed'])
def test_handson_rollout_across_chunks_and_early_stop(monkeypatch,
                                                      rollout_environment,
                                                      receipt_error):
    env, cfg, lb = rollout_environment
    if receipt_error:
        lb.collect_row.return_value.update(
            status='invalid', success=None, reason=receipt_error)
    assert (env.output_dir / 'SUITE.json').is_file()
    assert (env.output_dir / 'MANIFEST.jsonl').is_file()
    spec, = env.tasks()
    job, = build_episode_jobs([spec], 1, 0, 'sess')
    client = build_policy_client_from_cfg(
        cfg.evaluation.policy_client,
        default_args=dict(transport=cfg.transport))
    predictions = []

    def predict(packet):
        assert set(packet) == {
            'front', 'wrist_left', 'wrist_right', 'state', 'task_description'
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
    res, = execute_assignment(
        env,
        [client],
        EpisodeAssignment([job]),
        max_episode_steps=1000,
        execute_horizon=cfg.evaluation.execute_horizon,
        stop_on_success=False,
        save_videos=True,
        execution_policy=ExecutionPolicy.from_environment(env),
    )
    assert res.success is (receipt_error is None)
    if receipt_error:
        assert res.info['native_trial_status'] == 'invalid'
        assert res.info['native_trial_reason'] == receipt_error
    assert res.model_calls == 2
    assert res.steps == res.info['native_steps'] == 21
    assert len(res.info['video_paths']) == 1
    assert len(predictions) == 2
    expected = np.r_[predictions[0][:16], predictions[1][:5]]
    episode = Path(res.info['native_output'])
    native = np.load(episode / 'executed.npy')
    np.testing.assert_allclose(native[:, 32], expected)
    np.testing.assert_allclose(native[:, 6], -expected)
    np.testing.assert_allclose(
        native[0, 26:29], [-0.00014220, -0.00999899, 0.00000627], atol=1e-7)
    np.testing.assert_allclose(native[0, :3], 0, atol=1e-7)
    assert json.loads(
        (episode.parent / 'ATTEMPT.json').read_text())['exit_code'] == 0
    assert (episode / 'scene-cache').exists() is (receipt_error is not None)


def test_buffered_steps_snapshot_reused_action(rollout_environment):
    env, _, _ = rollout_environment
    env.configure_video_recording(False, None)
    task, = env.tasks()
    _, info = env.reset(
        task, 0, environment_seed=None, environment_case_index=0)
    action = np.empty(52, dtype=np.float32)
    for index in range(32):
        action.fill(index)
        env.step(action)
    episode = Path(info['native_output'])
    executed = np.load(episode / 'executed.npy')
    np.testing.assert_array_equal(executed[:, 0], np.arange(21))
    assert not (episode / 'policy_000' / 'main.mp4').exists()


@pytest.mark.parametrize('terminal,recorded', [('RESULT.json', False),
                                               ('RESULT.json', True),
                                               ('ERROR.json', False)])
def test_replay_archives_receipts_and_preserves_other_directories(
        rollout_environment, terminal, recorded):
    env, _, lb = rollout_environment
    task, = env.tasks()
    case = lb.trial_dir(env.output_dir, task.task_id, 0)
    notes = case / 'attempt_00' / 'notes'
    notes.parent.mkdir(parents=True)
    notes.write_bytes(b'keep')
    previous = case / 'attempt_01'
    (previous / 'episode').mkdir(parents=True)
    payload = (b'{"error":"RecordingOriginStabilityError(unstable)"}'
               if terminal == 'ERROR.json' else b'{}')
    (previous / 'episode' / terminal).write_bytes(payload)
    if recorded:
        (previous / 'ATTEMPT.json').write_bytes(b'{"exit_code":0}')
    failed = case / 'attempt_02'
    error = failed / 'episode' / 'ERROR.json'
    error.parent.mkdir(parents=True)
    error.write_bytes(b'{"error":"ordinary failure"}')

    _, info = env.reset(
        task, 0, environment_seed=None, environment_case_index=0)
    current = Path(info['native_output']).parent
    archived, = case.glob('superseded-attempt_01-*')
    assert (archived / 'episode' / terminal).read_bytes() == payload
    assert (archived / 'ATTEMPT.json').exists() == recorded
    assert notes.read_bytes() == b'keep'
    assert error.read_bytes() == b'{"error":"ordinary failure"}'
    assert current.name == 'attempt_03'
    assert lb.attempt_dirs(env.output_dir, task.task_id,
                           0) == [notes.parent, failed, current]


def test_candidate_lock_covers_the_active_trial(rollout_environment):
    env, _, lb = rollout_environment
    task, = env.tasks()
    args = dict(environment_seed=None, environment_case_index=0)
    _, info = env.reset(task, 0, **args)
    episode = Path(info['native_output'])
    peer = handson.HandsOnEnvironment(
        output_dir=env.output_dir, native_timeout_s=0.1)
    peer.setup()
    try:
        with pytest.raises(
                TimeoutError, match='waiting for HandsOn candidate'):
            peer.reset(task, 0, **args)
        assert lb.attempt_dirs(env.output_dir, task.task_id,
                               0) == [episode.parent]
        peer.native_timeout_s = env.native_timeout_s
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(peer.reset, task, 0, **args)
            done, _ = wait([waiting], timeout=0.1)
            assert not done
            env.close()
            _, next_info = waiting.result(timeout=peer.native_timeout_s)
        assert (episode / 'scene-cache' / 'converted' / 'scene.usd').is_file()
        assert Path(next_info['native_output']).parent != episode.parent
    finally:
        peer.close()


@pytest.mark.parametrize('receipt_candidate', [0, 1])
def test_replay_checks_receipts_before_archiving(rollout_environment,
                                                 receipt_candidate):
    env, _, lb = rollout_environment
    task, = env.tasks()
    case = lb.trial_dir(env.output_dir, task.task_id, 0)
    prior = case / 'attempt_00' / 'episode' / 'RESULT.json'
    prior.parent.mkdir(parents=True)
    prior.write_bytes(b'{}')
    rejected = case / 'attempt_01'
    (rejected / 'episode').mkdir(parents=True)
    (rejected / 'episode' / 'ERROR.json'
     ).write_text('{"error":"RecordingOriginStabilityError(unstable)"}')
    (rejected / 'ATTEMPT.json').write_text(
        json.dumps(dict(candidate=receipt_candidate)))
    args = dict(environment_seed=None, environment_case_index=0)
    if receipt_candidate == 0:
        result = env.reset(task, 0, **args)
        assert isinstance(result, CaseRejection)
        assert lb.attempt_dirs(env.output_dir, task.task_id, 0) == [rejected]
        archive, = case.glob('superseded-attempt_00-*')
        assert (archive / 'episode' / prior.name).read_bytes() == b'{}'
    else:
        with pytest.raises(ValueError, match='Mismatched HandsOn attempt'):
            env.reset(task, 0, **args)
        assert prior.read_bytes() == b'{}'


def test_candidate_rejects_linked_layout(rollout_environment, tmp_path):
    env, _, _ = rollout_environment
    task, = env.tasks()
    other = tmp_path / 'other'
    other.mkdir()
    (env.output_dir / 'trials').symlink_to(other, target_is_directory=True)
    with pytest.raises(OSError):
        env.reset(task, 0, environment_seed=None, environment_case_index=0)
    assert list(other.iterdir()) == []


@pytest.mark.parametrize('change', ['replacement', 'symlink', 'mount'])
def test_cache_cleanup_preserves_unowned_data(rollout_environment, monkeypatch,
                                              change):
    env, _, _ = rollout_environment
    task, = env.tasks()
    _, info = env.reset(
        task, 0, environment_seed=None, environment_case_index=0)
    episode = Path(info['native_output'])
    cache = episode / 'scene-cache'
    original = episode / 'original'
    if change == 'mount':
        # Model a separate mount on the same device without mount privileges.
        marker = cache / 'converted' / 'scene.usd'
        directory = marker.parent.stat()
        mount_id = handson._mount_id

        def mount(fd):
            return 'other' if os.path.samestat(os.fstat(fd),
                                               directory) else mount_id(fd)

        monkeypatch.setattr(handson, '_mount_id', mount)
    else:
        cache.rename(original)
        if change == 'symlink':
            cache.symlink_to(original, target_is_directory=True)
        else:
            cache.mkdir()
        marker = cache / 'keep'
        marker.write_bytes(b'keep')

    with pytest.warns(RuntimeWarning, match='Skipped HandsOn cleanup'):
        for _ in range(32):
            result = env.step(np.zeros(52, dtype=np.float32))
    assert result.info['native_trial_status'] == 'scored'
    assert marker.is_file()
    assert json.loads(
        (episode.parent / 'ATTEMPT.json').read_text())['exit_code'] == 0


@pytest.mark.parametrize('failure,message,exit_code', [
    ('crash', 'failed after 2 attempts', 134),
    ('timeout', 'stalled', 'timeout'),
])
def test_handson_rejection_and_retry_outcomes(monkeypatch, tmp_path, failure,
                                              message, exit_code):
    lb = _install_fake_handson(monkeypatch)

    outcomes = iter(['reject', failure, failure])

    def native_command(task_id, seed, output):
        mode = next(outcomes)
        if mode == 'timeout':
            return [sys.executable, '-c', 'import time; time.sleep(60)'], None
        if mode == 'reject':
            code, reason = 1, "RecordingOriginStabilityError('unstable')"
        else:
            code, reason = 134, 'RuntimeError("kit crash")'
        output.mkdir(parents=True)
        (output / 'ERROR.json').write_text(json.dumps(dict(error=reason)))
        return [sys.executable, '-S', '-c', f'raise SystemExit({code})'], None

    env = handson.HandsOnEnvironment(
        output_dir=tmp_path / 'native', max_attempts=2, native_timeout_s=1)
    monkeypatch.setattr(env, '_build_command', native_command)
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
        package = tmp_path / 'handson'
        package.mkdir()
        (package / '__init__.py').touch()
        (package / 'evaluation.py').write_text(
            dedent("""\
            import json, os, subprocess, sys
            cli = cameras = task_contracts = sys.modules[__name__]
            def configure():
                os.environ.pop('HANDSON_ISAACSIM_RENDERER_GPU', None)
            def capture_split_views():
                return list(range(6))
            def write_new(path, payload):
                return payload
            def main():
                if '--worker' not in sys.argv:
                    cmd = [sys.executable, '-m', 'handson.evaluation']
                    child = subprocess.Popen(cmd + sys.argv[1:] + ['--worker'])
                    raise SystemExit(child.wait())
                configure()
                receipt = write_new('camera.json', dict(renders_per_view=6))
                gpu = os.environ['HANDSON_ISAACSIM_RENDERER_GPU']
                print(json.dumps([gpu, capture_split_views(),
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


if __name__ == '__main__':
    _native_rollout()
