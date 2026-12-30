# Verbatim copies from https://github.com/open-mmlab/mmpose at commit 759b39c (Apache-2.0, Copyright (c) OpenMMLab, see
# https://github.com/open-mmlab/mmpose/blob/main/LICENSE):
#   projects/rtmpose3d/rtmpose3d/utils.py: get_simcc_maximum
#   projects/rtmpose3d/rtmpose3d/simcc_3d_label.py: SimCC3DLabel.decode without its DARK branch, which RTMW3D's configs
#     leave off; __init__ keeps the three attributes it reads.
# Used as references in the tests of pose_estimation.
from typing import Tuple

import numpy as np


def get_simcc_maximum(simcc_x: np.ndarray,
                      simcc_y: np.ndarray,
                      simcc_z: np.ndarray,
                      apply_softmax: bool = False
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Get maximum response location and value from simcc representations.

    Note:
        instance number: N
        num_keypoints: K
        heatmap height: H
        heatmap width: W

    Args:
        encoded_keypoints (dict): encoded keypoints with simcc representations.
        apply_softmax (bool): whether to apply softmax on the heatmap.
            Defaults to False.

    Returns:
        tuple:
        - locs (np.ndarray): locations of maximum heatmap responses in shape
            (K, 2) or (N, K, 2)
        - vals (np.ndarray): values of maximum heatmap responses in shape
            (K,) or (N, K)
    """
    assert isinstance(simcc_x, np.ndarray), 'simcc_x should be numpy.ndarray'
    assert isinstance(simcc_y, np.ndarray), 'simcc_y should be numpy.ndarray'
    assert isinstance(simcc_z, np.ndarray), 'simcc_z should be numpy.ndarray'
    assert simcc_x.ndim == 2 or simcc_x.ndim == 3, (
        f'Invalid shape {simcc_x.shape}')
    assert simcc_y.ndim == 2 or simcc_y.ndim == 3, (
        f'Invalid shape {simcc_y.shape}')
    assert simcc_z.ndim == 2 or simcc_z.ndim == 3, (
        f'Invalid shape {simcc_z.shape}')
    assert simcc_x.ndim == simcc_y.ndim == simcc_z.ndim, (
        f'{simcc_x.shape} != {simcc_y.shape} or {simcc_z.shape}')

    if simcc_x.ndim == 3:
        n, k, _ = simcc_x.shape
        simcc_x = simcc_x.reshape(n * k, -1)
        simcc_y = simcc_y.reshape(n * k, -1)
        simcc_z = simcc_z.reshape(n * k, -1)
    else:
        n = None

    if apply_softmax:
        simcc_x = simcc_x - np.max(simcc_x, axis=1, keepdims=True)
        simcc_y = simcc_y - np.max(simcc_y, axis=1, keepdims=True)
        simcc_z = simcc_z - np.max(simcc_z, axis=1, keepdims=True)
        ex, ey, ez = np.exp(simcc_x), np.exp(simcc_y), np.exp(simcc_z)
        simcc_x = ex / np.sum(ex, axis=1, keepdims=True)
        simcc_y = ey / np.sum(ey, axis=1, keepdims=True)
        simcc_z = ez / np.sum(ez, axis=1, keepdims=True)

    x_locs = np.argmax(simcc_x, axis=1)
    y_locs = np.argmax(simcc_y, axis=1)
    z_locs = np.argmax(simcc_z, axis=1)
    locs = np.stack((x_locs, y_locs, z_locs), axis=-1).astype(np.float32)
    max_val_x = np.amax(simcc_x, axis=1)
    max_val_y = np.amax(simcc_y, axis=1)

    mask = max_val_x > max_val_y
    max_val_x[mask] = max_val_y[mask]
    vals = max_val_x
    locs[vals <= 0.] = -1

    if n is not None:
        locs = locs.reshape(n, k, 3)
        vals = vals.reshape(n, k)

    return locs, vals


class SimCC3DLabel:

    def __init__(self, input_size, simcc_split_ratio, z_range):
        self.input_size = input_size
        self.simcc_split_ratio = simcc_split_ratio
        self.z_range = z_range

    def decode(self, x: np.ndarray, y: np.ndarray, z: np.ndarray):
        keypoints, scores = get_simcc_maximum(x, y, z)

        # Unsqueeze the instance dimension for single-instance results
        if keypoints.ndim == 2:
            keypoints = keypoints[None, :]
            scores = scores[None, :]

        keypoints /= self.simcc_split_ratio
        keypoints_simcc = keypoints.copy()
        keypoints_z = keypoints[..., 2:3]

        keypoints[..., 2:3] = (keypoints_z /
                               (self.input_size[-1] / 2) - 1) * self.z_range
        return keypoints, keypoints_simcc, scores
