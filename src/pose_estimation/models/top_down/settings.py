from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ...input_sampling import PixelNormalization
from ...keypoints import BodyPart, KeypointLayout, StandardLayout
from .backends.backend import TopDownBackend
from .backends.rtmpose import RtmPoseParameters
from .backends.vitpose import VitPoseParameters
from .crop_settings import CropSettings


@dataclass(frozen=True, kw_only=True)
class TopDownSettings:
    """
    Everything needed to load and run a top-down estimator: the ``top_down`` section of a configuration.

    ``backend`` names the model family and ``parameters`` holds the fields of that backend's parameter dataclass only
    (``VitPoseParameters`` or ``RtmPoseParameters``), built into ``backend_parameters``; missing fields take their
    defaults, and two settings are equal when they build equal parameters and agree on every other field. The other
    fields are shared by every backend. ``TopDownLoader`` loads the estimator.

    Attributes
    ----------
    backend : TopDownBackend
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass, as the section writes them; not compared.
    weights : WeightsSettings
        ``POSE_WEIGHTS`` weights, or a local file: a ``model.safetensors`` for ViTPose (with
        ``parameters.config_path``), an ``.onnx`` model for RTMPose, used for its license only with ``runtime``
        ``triton``. For ViTPose with ``onnx`` or ``triton``, ``name`` is the export directory and ``license`` that of
        the weights the export was made from.
    layout : StandardLayout
        Keypoint layout the model predicts.
    body_parts : tuple[str, ...]
        Body parts the results hold, by ``BodyPart`` value such as ``[face, right_hand]``; empty holds every keypoint.
        The model still estimates every keypoint; the results then hold the union of the parts in layout order, while
        person scores and boxes stay those of the whole person.
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    cropping : CropSettings
        Padding of the person boxes and library cutting the crops.
    pixels : PixelNormalization
        Mean, standard deviation and channel order of the model inputs.
    is_flip_test : bool
        Whether every crop also runs mirrored and the outputs are averaged, mmpose's flip test: about +1 AP for twice
        the model work. The evaluation configs of mmpose and ViTPose enable it; mmdeploy's SDK pipelines do not.
    triton_model_name : str | None
        Name of the RTMPose model on the Triton server for ``runtime`` ``triton``; ViTPose exports record theirs.
    execution : RuntimeSettings
        How the model runs: device, precision, runtime, and ``batch_size``, the most crops per model call, mirrored
        ones included; persons of all images are batched together. ViTPose runs with ``pytorch``, or once
        ``VitPoseExporter`` has exported it with ``onnx`` or ``triton``, as RTMPose does.
    backend_parameters : VitPoseParameters | RtmPoseParameters
        The backend's parameter dataclass built from ``parameters``, compared in their place; not a section field.

    Raises
    ------
    ValueError
        If the parameters are invalid for the backend, ``body_parts`` holds an unknown name or a part ``layout`` does
        not define, a size is not positive, or ``execution.batch_size`` is below 2 with the flip
        test.
    TypeError
        If a parameter has a value of another type.
    """

    backend: TopDownBackend
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: WeightsSettings
    layout: StandardLayout
    body_parts: tuple[str, ...] = ()
    input_width: int
    input_height: int
    cropping: CropSettings = field(default_factory=CropSettings)
    pixels: PixelNormalization = field(default_factory=PixelNormalization)
    is_flip_test: bool = False
    triton_model_name: str | None = None
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
    backend_parameters: VitPoseParameters | RtmPoseParameters = field(init=False)

    def __post_init__(self) -> None:
        _ = self.output_layout  # Reports unknown or unsupported body parts.
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(f"the input size must be positive. got {self.input_width}x{self.input_height}")
        if self.is_flip_test and self.execution.batch_size < 2:
            raise ValueError("the flip test needs a batch_size of at least 2, for a crop and its mirror image.")
        object.__setattr__(self, "backend_parameters", self.backend.build_parameters(self.parameters))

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
