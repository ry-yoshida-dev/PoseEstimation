from typing import TYPE_CHECKING

from .conversion import (
    BODY25_TO_COCO,
    COCO_TO_BODY25,
    COCO_TO_HUMAN36M,
    HALPE_TO_BODY25,
    HALPE_TO_COCO,
    WHOLEBODY_TO_BODY25,
    WHOLEBODY_TO_COCO,
    WHOLEBODY_TO_FACE,
    WHOLEBODY_TO_LEFT_HAND,
    WHOLEBODY_TO_RIGHT_HAND,
    DerivedKeypoint,
    DerivedScorePolicy,
    LayoutConversion,
)
from .keypoints import (
    COCO_17,
    COCO_WHOLEBODY_133,
    FACE_68,
    HALPE_26,
    HAND_21,
    HUMAN36M_17,
    MPII_16,
    OPENPOSE_BODY_25,
    Body25Keypoint,
    BodyPart,
    CocoKeypoint,
    Edge,
    EdgeSidePolicy,
    FaceKeypoint,
    HalpeKeypoint,
    HandKeypoint,
    Human36mKeypoint,
    KeypointGroup,
    KeypointLayout,
    KeypointReference,
    KeypointSelector,
    LateralName,
    MpiiKeypoint,
    Side,
    StandardLayout,
    WholeBodyKeypoint,
)
from .metrics import ObjectKeypointSimilarity
from .poses import (
    CoordinateSpace,
    ImageCoordinateSpace,
    PixelOrigin,
    PoseBatch,
    PoseSelection,
    PoseSequence,
    SpatialCoordinateSpace,
    SpatialReference,
)

if TYPE_CHECKING:
    from .visualization import (
        DEFAULT_PALETTE,
        BoxShape,
        ColorMode,
        ConfidenceOpacity,
        PartScale,
        PersonLabel,
        PoseStyle,
        PoseVisualizer,
        ReferenceLength,
        SidePalette,
        SizeReference,
        SizeRule,
    )

# Visualization needs the optional ``visualization`` extra (Pillow and OpenCV through ImageDrawing), so its names
# are imported on first access: ``import pose_estimation`` stays NumPy-only.
_VISUALIZATION_NAMES: frozenset[str] = frozenset(
    {
        "DEFAULT_PALETTE",
        "BoxShape",
        "ColorMode",
        "ConfidenceOpacity",
        "PartScale",
        "PersonLabel",
        "PoseStyle",
        "PoseVisualizer",
        "ReferenceLength",
        "SidePalette",
        "SizeReference",
        "SizeRule",
    }
)


def __getattr__(name: str) -> object:
    if name in _VISUALIZATION_NAMES:
        from . import visualization

        value: object = getattr(visualization, name)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BODY25_TO_COCO",
    "COCO_17",
    "COCO_TO_BODY25",
    "COCO_TO_HUMAN36M",
    "COCO_WHOLEBODY_133",
    "DEFAULT_PALETTE",
    "FACE_68",
    "HALPE_26",
    "HALPE_TO_BODY25",
    "HALPE_TO_COCO",
    "HAND_21",
    "HUMAN36M_17",
    "MPII_16",
    "OPENPOSE_BODY_25",
    "WHOLEBODY_TO_BODY25",
    "WHOLEBODY_TO_COCO",
    "WHOLEBODY_TO_FACE",
    "WHOLEBODY_TO_LEFT_HAND",
    "WHOLEBODY_TO_RIGHT_HAND",
    "Body25Keypoint",
    "BodyPart",
    "BoxShape",
    "CocoKeypoint",
    "ColorMode",
    "ConfidenceOpacity",
    "CoordinateSpace",
    "DerivedKeypoint",
    "DerivedScorePolicy",
    "Edge",
    "EdgeSidePolicy",
    "FaceKeypoint",
    "HalpeKeypoint",
    "HandKeypoint",
    "Human36mKeypoint",
    "ImageCoordinateSpace",
    "KeypointGroup",
    "KeypointLayout",
    "KeypointReference",
    "KeypointSelector",
    "LateralName",
    "LayoutConversion",
    "MpiiKeypoint",
    "ObjectKeypointSimilarity",
    "PartScale",
    "PersonLabel",
    "PixelOrigin",
    "PoseBatch",
    "PoseSelection",
    "PoseSequence",
    "PoseStyle",
    "PoseVisualizer",
    "ReferenceLength",
    "Side",
    "SidePalette",
    "SizeReference",
    "SizeRule",
    "SpatialCoordinateSpace",
    "SpatialReference",
    "StandardLayout",
    "WholeBodyKeypoint",
]
