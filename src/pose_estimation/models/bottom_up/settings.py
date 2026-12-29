from dataclasses import dataclass, field

from image_container import ChannelOrder
from image_tools import SamplingLibrary
from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ...keypoints import BodyPart, KeypointLayout, StandardLayout
from ..input_sampler import InputSampler
from .parameters import RtmoParameters


@dataclass(frozen=True, kw_only=True)
class BottomUpSettings:
    """
    Everything needed to load and run the one-stage estimator RTMO: the ``bottom_up`` section of a configuration.

    ``BottomUpLoader`` loads the estimator. The presets under ``config/bottom_up/`` write every field but RTMO's
    ``nms_score_threshold``, which only its parameters hold.

    Attributes
    ----------
    parameters : RtmoParameters
        Score thresholds and letterbox fill of RTMO.
    weights : WeightsSettings
        ``POSE_WEIGHTS`` weights, or a local ``.onnx`` model. With ``runtime`` ``triton``, used for their license only.
    layout : StandardLayout
        Keypoint layout the model predicts.
    body_parts : tuple[str, ...]
        Body parts the results hold, by ``BodyPart`` value such as ``[face, right_hand]``; empty holds every keypoint.
        The model still estimates every keypoint; the results then hold the union of the parts in layout order, while
        persons are found, scored and boxed as without it.
    input_width : int
        Model input width in pixels, a multiple of 32.
    input_height : int
        Model input height in pixels, a multiple of 32.
    channel_order : ChannelOrder
        Channel order the model takes, ``rgb`` or ``bgr``. RTMO's mmdeploy pipeline feeds it BGR pixels as they are,
        with ``to_rgb: false`` and no normalization.
    sampler : SamplingLibrary | None
        Which implementation letterboxes images given to the NumPy API. None takes OpenCV for a model on the CPU and
        PyTorch for any other device.
    triton_model_name : str | None
        Name of the model on the Triton server for ``runtime`` ``triton``.
    execution : RuntimeSettings
        How the model runs: device, precision, runtime, which is ``onnx`` or ``triton``, and ``batch_size``, the most
        images per model call.

    Raises
    ------
    ValueError
        If the parameters are invalid, ``body_parts`` holds an unknown name or a part ``layout`` does not define, a size
        is not positive or not a multiple of 32, or ``channel_order`` is not RGB or BGR.
    """

    parameters: RtmoParameters = field(default_factory=RtmoParameters)
    weights: WeightsSettings
    layout: StandardLayout = StandardLayout.COCO_17
    body_parts: tuple[str, ...] = ()
    input_width: int = 640
    input_height: int = 640
    channel_order: ChannelOrder = ChannelOrder.BGR
    sampler: SamplingLibrary | None = None
    triton_model_name: str | None = None
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        _ = self.output_layout  # Reports unknown or unsupported body parts.
        if self.input_width <= 0 or self.input_height <= 0 or self.input_width % 32 or self.input_height % 32:
            raise ValueError(
                f"the input size must be a positive multiple of 32. got {self.input_width}x{self.input_height}"
            )
        InputSampler.check_channel_order(self.channel_order)

    @property
    def output_layout(self) -> KeypointLayout:
        """
        Keypoint layout of the results: ``layout`` restricted to ``body_parts``.

        Returns
        -------
        KeypointLayout
            The restricted layout, or the whole one when ``body_parts`` is empty.
        """
        return self.layout.layout.restricted_to(BodyPart.from_names(self.body_parts))
