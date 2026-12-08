"""Convert HandsOn world-frame EEF52 and front-camera-frame EEF58 poses."""

import numpy as np

# Fixed reference frame of the released policy, from the HandsOn main camera
# nominal_world_pose_opengl calibration.
CAMERA_GL = np.array([[
    -0.014220153337992288, 0.7755673042883466, -0.6311047011058869,
    -0.6548241839280105
],
                      [
                          -0.9998986917290155, -0.010633820792906755,
                          0.009461930772723715, 0.012561357233655243
                      ],
                      [
                          0.0006273098496439866, 0.6311753150862691,
                          0.7756399474679606, 1.5471263727537892
                      ], [0., 0., 0., 1.]])
CAMERA_CV = CAMERA_GL @ np.diag([1, -1, -1, 1])
# Columns are the unified x, y, z axes expressed in the Wuji1 palm.
PALM_AXES = np.array([[[0, -1, 0], [0, 0, -1], [1, 0, 0]],
                      [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]])


def _hand_vectors(values, width):
    values = np.asarray(values)
    if values.shape[-1:] != (2 * width, ) or not np.isfinite(values).all():
        raise ValueError(
            f'Expected finite bimanual vectors ending in {2 * width}')
    return values.reshape(*values.shape[:-1], 2, width)


def _columns(matrix):
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)


def _rotation6d(value):
    """Gram–Schmidt on two columns, including collinear model predictions."""
    x, y = np.split(np.asarray(value, dtype=np.float64), 2, axis=-1)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    x = np.where(norm > 1e-12, x / np.maximum(norm, 1e-12), [1., 0., 0.])
    y = y - np.sum(x * y, axis=-1, keepdims=True) * x
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    if (norm <= 1e-12).any():
        basis = np.eye(3)[np.argmin(np.abs(x), axis=-1)]
        fallback = basis - np.sum(basis * x, axis=-1, keepdims=True) * x
        y = np.where(norm > 1e-12, y, fallback)
        norm = np.linalg.norm(y, axis=-1, keepdims=True)
    y = y / norm
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def _pack(position, orientation, joints):
    hands = np.concatenate((position, orientation, joints), axis=-1)
    with np.errstate(over='ignore'):
        poses = hands.reshape(*hands.shape[:-2], -1).astype(np.float32)
    if not np.isfinite(poses).all():
        raise ValueError('Converted HandsOn pose exceeds the float32 range')
    return poses


def world_to_camera(world):
    """Convert right-first world poses to left-first absolute camera poses."""
    from scipy.spatial.transform import Rotation

    hand = _hand_vectors(world, 26)[..., ::-1, :]
    pos = (hand[..., :3] - CAMERA_CV[:3, 3]) @ CAMERA_CV[:3, :3]
    rotation = Rotation.from_rotvec(
        np.ascontiguousarray(hand[..., 3:6]).reshape(-1, 3)).as_matrix()
    rotation = rotation.reshape(*hand.shape[:-1], 3, 3)
    unified = CAMERA_CV[:3, :3].T @ rotation @ PALM_AXES
    # The certified Wuji2 anatomical aliases have the same 20 slots as EEF52.
    return _pack(pos, _columns(unified), hand[..., 6:])


def camera_to_world(unified):
    """Convert a camera-frame action chunk to physical world EEF52."""
    from scipy.spatial.transform import Rotation

    hand = _hand_vectors(unified, 29)
    pos = hand[..., :3] @ CAMERA_CV[:3, :3].T + CAMERA_CV[:3, 3]
    rotation = CAMERA_CV[:3, :3] @ _rotation6d(
        hand[..., 3:9]) @ PALM_AXES.transpose(0, 2, 1)
    rotvec = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec()
    rotvec = rotvec.reshape(*hand.shape[:-1], 3)
    return _pack(pos[..., ::-1, :], rotvec[..., ::-1, :], hand[..., ::-1, 9:])
