import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from fluxthemis.engines.runners.episode import build_episode_jobs
from fluxthemis.engines.runners.resume import canonical_jobs
from fluxthemis.environments.sim import pear
from fluxthemis.structures import EpisodeInterruption


def test_released_pear_manifest():
    pytest.importorskip('pear.envs.robodojo')
    env = pear.PearEnvironment('.')
    assert {
        task: len(rows)
        for task, rows in env.cases.items()
    } == {
        'general_pickup': 163,
        'align_blocks': 165
    }
    for task, rows in env.cases.items():
        omitted = {(0, 29), (1, 5)} if task == 'general_pickup' else set()
        assert [(c['layout_set'], c['layout_id'])
                for c in rows] == [(s, i) for s in range(3) for i in range(55)
                                   if (s, i) not in omitted]
        assert all(c['config_name'] == 'arx_x5' and c['random_seed'] == 0
                   for c in rows)


@pytest.mark.parametrize('reason',
                         ['success', 'unstable', 'time_limit', 'task_failure'])
def test_pear_native_decision_and_lost_case(tmp_path, monkeypatch, reason):
    path = tmp_path / 'manifest.json'
    path.write_text(
        json.dumps(
            dict(env=[
                dict(
                    task_name=['general_pickup'],
                    layout_set=[1],
                    layout_id='4,6-8',
                    config_name=['arx_x5'],
                    random_seed=[0])
            ])))
    monkeypatch.setattr(pear, 'manifest_path', lambda: path)
    directory = tmp_path / 'Assets/Eval_Layout/RoboDojo/arx_x5/1'
    directory.mkdir(parents=True)
    for i in range(9):
        if i != 5:
            (directory / f'general_pickup_{i}.json').touch()
    env = pear.PearEnvironment(tmp_path)
    assert env.validate_layouts(1) == {'general_pickup': 1}
    with pytest.raises(FileNotFoundError, match='0..6'):
        env.validate_layouts(2)
    (directory / 'general_pickup_5.json').touch()
    env = pear.PearEnvironment(tmp_path)
    task, = env.tasks()
    jobs = build_episode_jobs([task], 4, 17, 'run')
    assert [job.environment_seed for job in jobs] == [0] * 4
    assert [job.policy_seed for job in jobs] == [17, 18, 19, 20]
    restored = canonical_jobs(
        dict(
            tasks=[dict(task_id=task.task_id, metadata=task.metadata)],
            task_ids=[task.task_id],
            base_seed=17,
            episodes_per_task_by_task={task.task_id: 4},
            total_episodes=4))
    assert [r['environment_seed'] for r in restored] == [0] * 4
    keys = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
    schema = dict(
        left_arm=keys,
        right_arm=keys,
        left_gripper=('width', ),
        right_gripper=('width', ))
    env.native = SimpleNamespace(
        SCHEMA=schema, START_TIMEOUT_S=1, OPEN_TIMEOUT_S=1, STEP_TIMEOUT_S=1)
    quantities = iter(range(14))
    state = {p: {k: next(quantities) for k in ks} for p, ks in schema.items()}
    frames = [np.full((8, 12, 3), i, np.uint8) for i in range(3)]
    ready = dict(
        done=False,
        instruction='pick one block',
        images=frames,
        state=state,
        rewards=[],
        outcome=None,
        env_end_reason=None)
    ended = dict(
        done=True,
        images=None,
        rewards=[float(reason == 'success')],
        outcome='done',
        env_end_reason=reason)
    replies = iter([EOFError(), ready, ended])
    requests = []

    def call(request, timeout):
        requests.append(request)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return pickle.dumps(reply)

    env.process = SimpleNamespace(
        start=lambda: None,
        wait_ready=lambda t: True,
        conn=None,
        call=call,
        log_path='isaac.log')
    job = jobs[1]
    identity = dict(
        environment_seed=job.environment_seed,
        environment_case_index=job.environment_case_index)
    assert isinstance(
        env.reset(task, job.episode_index, **identity), EpisodeInterruption)
    obs, info = env.reset(task, job.episode_index, **identity)
    assert info['pear_case']['layout_id'] == 6
    assert requests[1] == requests[0] == dict(
        op='open', env_args=env.cases[task.task_id][1])
    np.testing.assert_equal(obs['pear_state'], np.arange(14))
    assert [obs[k][0, 0, 0] for k in env.image_keys] == [0, 1, 2]
    step = env.step(np.arange(14))
    assert requests[-1] == dict(op='step', action=state)
    assert step.observation is None
    assert step.success is (reason == 'success')
    assert step.truncated is (reason == 'time_limit')
    assert step.terminated is (reason != 'time_limit')
    assert step.info == dict(
        pear_case=info['pear_case'], env_end_reason=reason, outcome='done')
