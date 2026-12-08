"""HandsOn evaluation with a FluxVLA OpenWAM-E2 camera-frame EEF58 service.

Runs the 66-task handson-eval-v1 multi_task benchmark (50 Core tasks at 100
trials and 16 Transfer tasks at 50 trials = 5,800 episodes) with 16 executed
EEF52 actions per replan and 6 ray-traced render passes per view. Model
weights, tokenizer, normalization and inference settings live in FluxVLA.
"""

_execute_steps = 16

_TRANSFER_TASKS = (
    'eval_comb01_cover_pitcher_and_box',
    'eval_comb02_open_laptop_and_click_mouse',
    'eval_comb03_pass_block_and_close_box',
    'eval_comb04_place_fruit_and_photograph_logo',
    'eval_comb05_scrub_bottle_then_fill_cup',
    'eval_comb06_season_and_stir',
    'eval_flex01_compress_sponge_into_mug',
    'eval_flex02_fold_towel_twice',
    'eval_flex03_pack_pillow',
    'eval_gen01_cover_lunchbox',
    'eval_gen02_open_trash_bin',
    'eval_gen03_orient_bottle_upright',
    'eval_gen04_pass_glue_stick',
    'eval_gen05_set_mixer_knobs',
    'eval_gen06_spray_shoe',
    'eval_gen07_stack_boxes',
)

themis = dict(
    transport=dict(
        image_keys=['front', 'wrist_left', 'wrist_right'],
        state_keys=['state'],
        unnorm_key='handson'),
    evaluation=dict(
        base_seed=0,
        environment=dict(
            type='HandsOnEnvironment',
            suite='all',
            action_horizon=_execute_steps,
            renders_per_view=6),
        episodes_per_task=100,
        episodes_per_task_overrides={task: 50
                                     for task in _TRANSFER_TASKS},
        max_episode_steps=10000,
        execute_horizon=_execute_steps,
        stop_on_success=False,
        evaluator=dict(type='HandsOnSuccessRateEvaluator'),
        policy_client=dict(
            type='HandsOnFluxVLAPolicyClient',
            pose_format='camera_eef58',
            execute_steps=_execute_steps),
        reporter=dict(type='FluxVLAEvaluationReporter')))
