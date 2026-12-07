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


def validate_action_chunk(actions: Any, *, execute_steps: int) -> np.ndarray:
    """Validate a finite float32 ``[T, 52]`` EEF52 action chunk."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 52 or not np.isfinite(
            actions).all():
        raise ValueError('HandsOn policy requires finite [T, 52] actions')
    if actions.shape[0] < execute_steps:
        raise ValueError(
            f'HandsOn policy returned {actions.shape[0]} actions, '
            f'fewer than execute_steps={execute_steps}')
    return actions


@POLICY_CLIENTS.register_module()
class HandsOnFluxVLAPolicyClient(FluxVLAPolicyClient):
    """FluxVLA ZMQ policy client for HandsOn physical EEF52 evaluation.

    Sends physical state in the configured coordinate frame, attaches
    ``execute_steps`` to each request, verifies replan alignment against
    ``execute_steps``, and checks that each returned chunk contains finite
    float32 ``[T, 52]`` actions covering ``execute_steps``. See the upstream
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
        return dict(execute_steps=self.execute_steps)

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
        if self.pose_format == 'camera_eef58':
            chunk = ActionChunk(
                actions=camera_to_world(chunk.actions),
                metadata=chunk.metadata)
        validate_action_chunk(chunk.actions, execute_steps=self.execute_steps)
        return chunk


__all__ = ['HandsOnFluxVLAPolicyClient']
