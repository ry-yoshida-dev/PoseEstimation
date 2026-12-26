import importlib
from functools import partial
from types import ModuleType

import numpy as np
import torch
from array_type import FloatArray

# The vendored MotionBERT code is untyped and excluded from type checking, so it is imported by name and wrapped here.
_MODEL: ModuleType = importlib.import_module("reference.motionbert_dstformer")
_DATA: ModuleType = importlib.import_module("reference.motionbert_data")


class MotionBertReference:
    """
    Typed access to the vendored MotionBERT code: its DSTformer, its data functions and the loop of ``infer_wild.py``.
    """

    @staticmethod
    def dstformer(
        dim_feat: int, dim_rep: int, depth: int, num_heads: int, mlp_ratio: float, max_length: int
    ) -> torch.nn.Module:
        """
        MotionBERT's own DSTformer as ``load_backbone`` builds it, in evaluation mode with random weights.
        """
        torch.manual_seed(0)
        model: torch.nn.Module = _MODEL.DSTformer(
            dim_in=3,
            dim_out=3,
            dim_feat=dim_feat,
            dim_rep=dim_rep,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_joints=17,
            maxlen=max_length,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            att_fuse=True,
        )
        # Zero-initialized embeddings would hide errors in how they are added, so every parameter is randomized.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(torch.randn_like(parameter) * 0.2)
        return model.eval()

    @staticmethod
    def crop_scale(motion: FloatArray) -> FloatArray:
        """
        ``crop_scale(motion, [1, 1])`` of ``lib/utils/utils_data.py``, motion of shape (T, 17, 3).
        """
        result: FloatArray = np.asarray(_DATA.crop_scale(motion.copy(), [1, 1]), dtype=np.float64)
        return result

    @staticmethod
    def flip_data(data: FloatArray) -> FloatArray:
        """
        ``flip_data`` of ``lib/utils/utils_data.py``.
        """
        result: FloatArray = np.asarray(_DATA.flip_data(data.copy()), dtype=np.float64)
        return result

    @staticmethod
    def normalize_pixels(motion: FloatArray, image_size: tuple[float, float]) -> FloatArray:
        """
        Pixel normalization of ``read_input`` for ``vid_size`` (``infer_wild.py --pixel``), motion of shape (T, 17, 3).
        """
        result: FloatArray = np.asarray(_DATA.normalize_pixels(motion.copy(), image_size), dtype=np.float64)
        return result

    @classmethod
    def infer_wild(
        cls,
        model: torch.nn.Module,
        motion: FloatArray,
        clip_length: int,
        is_flip: bool,
        is_root_relative: bool,
        image_size: tuple[float, float] | None,
    ) -> FloatArray:
        """
        Run the loop of ``infer_wild.py`` on one track of pixel keypoints with confidence, shape (T, 17, 3).

        ``image_size`` None takes ``crop_scale`` (the default), a size takes the ``--pixel`` normalization and maps
        the result back to pixels. ``crop_scale`` inputs stay float64 so that results compare tightly; the pixel
        normalization casts to float32 as ``read_input`` does.
        """
        normalized: FloatArray = (
            cls.crop_scale(motion) if image_size is None else cls.normalize_pixels(motion, image_size)
        )
        results: list[FloatArray] = []
        with torch.no_grad():
            for start in range(0, normalized.shape[0], clip_length):
                batch_input: FloatArray = normalized[np.newaxis, start : start + clip_length]
                predicted: FloatArray = cls._run(model, batch_input)
                if is_flip:
                    flipped: FloatArray = cls.flip_data(cls._run(model, cls.flip_data(batch_input)))
                    predicted = (predicted + flipped) / 2.0
                if is_root_relative:
                    predicted[:, :, 0, :] = 0
                else:
                    predicted[:, 0, 0, 2] = 0
                results.append(predicted)
        lifted: FloatArray = np.concatenate(np.hstack(results))
        if image_size is not None:
            lifted = lifted * (min(image_size) / 2.0)
            lifted[:, :, :2] = lifted[:, :, :2] + np.array(image_size) / 2.0
        return lifted

    @staticmethod
    def _run(model: torch.nn.Module, batch_input: FloatArray) -> FloatArray:
        output: torch.Tensor = model(torch.from_numpy(batch_input).float())
        result: FloatArray = output.double().numpy()
        return result
