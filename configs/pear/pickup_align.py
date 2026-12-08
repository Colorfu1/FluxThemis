"""PEAR pickup_align_all, one trajectory per published initial condition."""

themis = dict(
    transport=dict(
        image_keys=['cam_high', 'cam_left_wrist', 'cam_right_wrist'],
        state_keys=['pear_state'],
        unnorm_key='pear_pickup_align',
        request_timeout_s=1500,
    ),
    evaluation=dict(
        environment=dict(type='PearEnvironment', robodojo_root=None),
        policy_client=dict(
            type='FluxVLAPolicyClient', accept_policy_stop=True),
        reporter=dict(type='FluxVLAEvaluationReporter'),
        evaluator=dict(type='SuccessRateEvaluator'),
        base_seed=0,
        episodes_per_task=1,
        episodes_per_task_overrides=dict(general_pickup=163, align_blocks=165),
        # Upper bound from the response budget (one JSON consumes many tokens).
        max_episode_steps=256000,
        execute_horizon=1,
        stop_on_success=True,
    ),
)
