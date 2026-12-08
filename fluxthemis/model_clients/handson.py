"""Physical EEF52 ZMQ policy client for HandsOn evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fluxthemis.engines.utils import POLICY_CLIENTS
from fluxthemis.structures import ActionChunk

from .fluxvla_policy import FluxVLAPolicyClient
from .handson_geometry import camera_to_world, world_to_camera

DEFAULT_EXECUTE_STEPS = 16


def validate_execute_steps(execute_steps: int) -> int:
    """Validate a positive integer execution horizon."""
    if (isinstance(execute_steps, bool) or not isinstance(execute_steps, int)
            or execute_steps < 1):
        raise ValueError(
            f'execute_steps must be a positive int, got {execute_steps!r}')
    return execute_steps


@POLICY_CLIENTS.register_module()
class HandsOnFluxVLAPolicyClient(FluxVLAPolicyClient):
    """FluxVLA ZMQ policy client for HandsOn physical EEF52 evaluation.

    Sends measured state in the service's coordinate frame and converts its
    predictions to absolute right-first world EEF52 for the simulator.
    Checks that each chunk covers the configured execution horizon. See the
    HandsOn benchmark (https://github.com/llltttwww/HandsOn) for the physical
    EEF52 interface.

    Args:
        transport: ZMQ transport and observation/state key configuration.
        execute_steps: Number of EEF52 actions executed per replan.
        pose_format: Physical world EEF52 or left-first front-camera EEF58
            on the model connection. The simulator uses world EEF52.
        **kwargs: Forwarded to :class:`FluxVLAPolicyClient`.
    """

    def __init__(self,
                 transport: Mapping[str, Any],
                 *,
                 execute_steps: int = DEFAULT_EXECUTE_STEPS,
                 pose_format: str = 'world_eef52',
                 **kwargs: Any) -> None:
        super().__init__(transport, **kwargs)
        self.execute_steps = validate_execute_steps(execute_steps)
        if pose_format not in ('world_eef52', 'camera_eef58'):
            raise ValueError(f'Unknown HandsOn pose format {pose_format!r}')
        self.pose_format = pose_format

    def _extra_request_fields(self) -> Mapping[str, Any]:
        # World-EEF52 services use the executed prefix for their next replan.
        if self.pose_format == 'world_eef52':
            return dict(execute_steps=self.execute_steps)
        return {}

    def _validate_state(self, value: Any, name: str) -> np.ndarray:
        state = np.asarray(value)
        if (state.dtype != np.float32 or state.shape != (52, )
                or not np.isfinite(state).all()):
            raise ValueError(f'{name}: expected finite float32 EEF52')
        if self.pose_format == 'camera_eef58':
            return world_to_camera(state)
        return state

    def predict_action(self, observation: Mapping[str, Any],
                       context: Mapping[str, Any]) -> ActionChunk:
        """Predict one EEF52 action chunk at an aligned replan step."""
        if context['observation_id'] != (self._prediction_sequence *
                                         self.execute_steps):
            raise ValueError(
                f'HandsOn policy must execute {self.execute_steps} actions '
                'per replan')
        chunk = super().predict_action(observation, context)
        if not isinstance(chunk, ActionChunk):
            raise ValueError('The HandsOn policy must return actions')
        # The shared client has already decoded a finite float32 [T, A] chunk.
        actions = chunk.actions
        width = 58 if self.pose_format == 'camera_eef58' else 52
        if actions.shape[1] != width:
            raise ValueError(
                f'HandsOn {self.pose_format} requires [T, {width}] actions, '
                f'got {actions.shape}')
        if len(actions) < self.execute_steps:
            raise ValueError(
                f'HandsOn policy returned {len(actions)} actions, '
                f'fewer than execute_steps={self.execute_steps}')
        if self.pose_format == 'camera_eef58':
            world = camera_to_world(actions)
            if not np.isfinite(world).all():
                raise ValueError(
                    'HandsOn action exceeds the world EEF52 range')
            return ActionChunk(actions=world, metadata=chunk.metadata)
        return chunk


__all__ = ['HandsOnFluxVLAPolicyClient']
