from dataclasses import dataclass, field
from typing import ClassVar

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ...keypoints import BodyPart, KeypointLayout, StandardLayout
from .parameters import MotionBertParameters


@dataclass(frozen=True, kw_only=True)
class LifterSettings:
    """
    Everything needed to load and run the 3D pose lifter MotionBERT: the ``lifter`` section of a configuration.

    ``LifterLoader`` loads the lifter. The presets under ``config/lifting/`` write every field.

    Attributes
    ----------
    parameters : MotionBertParameters
        Network of the checkpoint, and how tracks are normalized, cut into clips and averaged.
    weights : WeightsSettings
        ``POSE_WEIGHTS`` weights, or a local checkpoint. With ``onnx`` or ``triton``, ``name`` is the export directory
        and ``license`` that of the weights the export was made from.
    body_parts : tuple[str, ...]
        Body parts the 3D poses hold, by ``BodyPart`` value such as ``[right_arm]``; empty holds every keypoint. The
        lifter still needs the whole Human3.6M skeleton as its input, so ``body_parts`` of the 2D estimator feeding it
        must be empty.
    execution : RuntimeSettings
        How the model runs: device, precision, runtime, and ``batch_size``, the most clips per model call, mirrored
        ones included. MotionBERT runs with ``pytorch``, or once ``MotionBertExporter`` has exported it with ``onnx``
        or ``triton``.

    Raises
    ------
    ValueError
        If the parameters are invalid, ``body_parts`` holds an unknown name or a part Human3.6M-17 does not define,
        or ``execution.batch_size`` is below 2 with the flip test.
    """

    LAYOUT: ClassVar[StandardLayout] = StandardLayout.HUMAN36M_17
    """Keypoint layout MotionBERT takes and returns."""

    parameters: MotionBertParameters = field(default_factory=MotionBertParameters)
    weights: WeightsSettings
    body_parts: tuple[str, ...] = ()
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        _ = self.output_layout  # Reports unknown or unsupported body parts.
        if self.parameters.is_flip_test and self.execution.batch_size < 2:
            raise ValueError("the flip test needs a batch_size of at least 2, for a clip and its mirror image.")

    @property
    def output_layout(self) -> KeypointLayout:
        """
        Keypoint layout of the results: Human3.6M-17 restricted to ``body_parts``.

        Returns
        -------
        KeypointLayout
            The restricted layout, or the whole one when ``body_parts`` is empty.
        """
        return self.LAYOUT.layout.restricted_to(BodyPart.from_names(self.body_parts))
