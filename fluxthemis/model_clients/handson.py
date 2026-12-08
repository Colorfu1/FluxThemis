"""Bridge the HandsOn simulator's world EEF52 and OpenWAM-E2's camera EEF58."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fluxthemis.engines.utils import POLICY_CLIENTS
from fluxthemis.structures import ActionChunk, positive_integer

from .fluxvla_policy import FluxVLAPolicyClient
from .handson_geometry import camera_to_world, world_to_camera


@POLICY_CLIENTS.register_module()
class HandsOnFluxVLAPolicyClient(FluxVLAPolicyClient):
    """Convert state and actions at the HandsOn OpenWAM-E2 policy boundary.

    Args:
        transport: FluxVLA ZMQ connection and observation keys.
        execute_steps: Simulator actions between predictions.
        pose_format: Wire format recorded in E2 configs (``camera_eef58``).
        **kwargs: Forwarded to :class:`FluxVLAPolicyClient`.
    """

    def __init__(self,
                 transport: Mapping[str, Any],
                 *,
                 execute_steps: int = 16,
                 pose_format: str = 'camera_eef58',
                 **kwargs: Any) -> None:
        if pose_format != 'camera_eef58':
            raise ValueError('HandsOn OpenWAM-E2 requires camera_eef58')
        super().__init__(transport, **kwargs)
        self.execute_steps = positive_integer(execute_steps, 'execute_steps')

    @staticmethod
    def _validate_state(value: Any, name: str) -> np.ndarray:
        state = np.asarray(value)
        if state.dtype != np.float32 or state.shape != (52, ):
            raise ValueError(f'{name}: expected a float32 EEF52 state')
        return world_to_camera(state)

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
        if len(chunk.actions) < self.execute_steps:
            raise ValueError(
                f'HandsOn policy returned {len(chunk.actions)} actions, '
                f'fewer than execute_steps={self.execute_steps}')
        return ActionChunk(camera_to_world(chunk.actions), chunk.metadata)


__all__ = ['HandsOnFluxVLAPolicyClient']
