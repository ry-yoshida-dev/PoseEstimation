import numpy as np
from array_type import FloatArray, UInt8Array

from pose_estimation import COCO_17, ImageCoordinateSpace, KeypointLayout, PixelOrigin, PoseBatch

# A standing person facing the camera, in units of body height, centered on the hips; the subject's left is +x.
_STANDING: dict[str, tuple[float, float]] = {
    "nose": (0.0, -0.86),
    "left_eye": (0.03, -0.89),
    "right_eye": (-0.03, -0.89),
    "left_ear": (0.07, -0.87),
    "right_ear": (-0.07, -0.87),
    "left_shoulder": (0.14, -0.70),
    "right_shoulder": (-0.14, -0.70),
    "left_elbow": (0.19, -0.45),
    "right_elbow": (-0.19, -0.45),
    "left_wrist": (0.21, -0.22),
    "right_wrist": (-0.21, -0.22),
    "left_hip": (0.09, 0.0),
    "right_hip": (-0.09, 0.0),
    "left_knee": (0.10, 0.26),
    "right_knee": (-0.10, 0.26),
    "left_ankle": (0.11, 0.52),
    "right_ankle": (-0.11, 0.52),
}


class SyntheticScene:
    """
    Synthetic poses and backgrounds that scale exactly with the image size.
    """

    @staticmethod
    def standing_coco(width: int, height: int, centers: list[tuple[float, float, float]]) -> FloatArray:
        """
        COCO poses of standing persons as fractions of the image: (center x, hip y, body height) each.
        """
        template: FloatArray = np.asarray([_STANDING[name] for name in COCO_17.names], dtype=np.float64)
        return np.stack([template * scale * height + np.asarray([x * width, y * height]) for x, y, scale in centers])

    @staticmethod
    def coco_batch(width: int, height: int, scores: FloatArray | None = None) -> PoseBatch[ImageCoordinateSpace]:
        """
        Two standing persons of different sizes, in pixel-corner coordinates so they scale exactly.
        """
        coordinates: FloatArray = SyntheticScene.standing_coco(width, height, [(0.3, 0.55, 0.6), (0.72, 0.6, 0.35)])
        space: ImageCoordinateSpace = ImageCoordinateSpace(
            width=width, height=height, pixel_origin=PixelOrigin.PIXEL_CORNER
        )
        return PoseBatch.create(COCO_17, space, coordinates, scores=scores)

    @staticmethod
    def spread_batch(layout: KeypointLayout, width: int, height: int) -> PoseBatch[ImageCoordinateSpace]:
        """
        One pose of any layout with keypoints spread on a circle, for smoke tests.
        """
        angles: FloatArray = np.linspace(0.0, 2.0 * np.pi, layout.size, endpoint=False)
        radius: float = 0.35 * min(width, height)
        coordinates: FloatArray = np.stack(
            [width / 2 + radius * np.cos(angles), height / 2 + radius * np.sin(angles)], axis=-1
        )[np.newaxis]
        return PoseBatch.create(layout, ImageCoordinateSpace(width=width, height=height), coordinates)

    @staticmethod
    def gradient(width: int, height: int) -> UInt8Array:
        """
        Smooth RGB gradient, identical up to scale at every size.
        """
        y, x = np.mgrid[0:height, 0:width]
        red: FloatArray = 40.0 + 120.0 * (x + 0.5) / width
        green: FloatArray = 60.0 + 80.0 * (y + 0.5) / height
        blue: FloatArray = np.full((height, width), 110.0)
        return np.stack([red, green, blue], axis=-1).astype(np.uint8)
