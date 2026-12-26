from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from image_container import ChannelOrder
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from ...images import PixelNormalization
from ...input_sampling import SamplingLibrary
from ...keypoints import BodyPart, KeypointLayout, StandardLayout
from ...runtime import ModelRuntime
from .method import BottomUpMethod
from .parameter import BottomUpParameters

if TYPE_CHECKING:
    from .estimator import BottomUpPoseEstimator


def _rtmo_pixels() -> PixelNormalization:
    # RTMO's mmdeploy pipeline feeds raw BGR pixels: no normalization and ``to_rgb: false``.
    return PixelNormalization(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), channel_order=ChannelOrder.BGR)


@dataclass(frozen=True, kw_only=True)
class BottomUpSettings(RuntimeSettings):
    """
    Everything needed to load and run a one-stage estimator: the ``bottom_up`` section of a configuration.

    ``method`` names the model family and ``parameters`` holds the fields of that method's parameter dataclass only
    (``RtmoParameters``), built by ``DataclassInitializer`` and validated on construction into ``method_parameters``;
    missing fields take their defaults, and two settings are equal when they build equal parameters and agree on every
    other field. The other fields are shared by every method; the runtime fields are those of InferenceEngine's
    ``RuntimeSettings``. The ONNX graphs run with ``runtime`` ``onnx`` or ``triton``. The presets under
    ``config/bottom_up/<method>/`` write every field but RTMO's ``nms_score_threshold``, which only its parameters
    hold.

    Attributes
    ----------
    method : BottomUpMethod
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass, as the section writes them; not compared.
    weights : str
        Name of ``POSE_WEIGHTS`` weights, or path of a local ``.onnx`` graph. With ``runtime`` ``triton``, used
        for licensing only.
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
    pixels : PixelNormalization
        Mean, standard deviation and channel order of the inputs: raw BGR pixels for RTMO.
    sampler : SamplingLibrary
        Which implementation letterboxes images given to the NumPy API.
    max_batch_size : int
        Most images per model call.
    triton_model_name : str | None
        Name of the model on the Triton server for ``runtime`` ``triton``.
    weights_license : License | None
        License of local weights, written by its SPDX identifier, e.g. ``Apache-2.0``; None checks them as
        undeclared. Catalog weights declare their own, so it must be None for them.
    method_parameters : BottomUpParameters
        The method's parameter dataclass built from ``parameters``, compared in their place; not a section field.

    Raises
    ------
    ValueError
        If the parameters are invalid, ``body_parts`` holds an unknown name or a part ``layout`` does not define, a size
        is not positive or not a multiple of 32, ``weights`` is blank,
        ``weights_license`` is given for catalog weights, the method does not run with ``runtime``, or a field of
        ``RuntimeSettings`` is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    method: BottomUpMethod = BottomUpMethod.RTMO
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: str
    layout: StandardLayout = StandardLayout.COCO_17
    body_parts: tuple[str, ...] = ()
    input_width: int = 640
    input_height: int = 640
    pixels: PixelNormalization = field(default_factory=_rtmo_pixels)
    sampler: SamplingLibrary = SamplingLibrary.TORCH
    max_batch_size: int = 8
    triton_model_name: str | None = None
    weights_license: License | None = None
    method_parameters: BottomUpParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        _ = self.output_layout  # Reports unknown or unsupported body parts.
        ModelRuntime.check_weights(self.weights, self.weights_license)
        if self.input_width <= 0 or self.input_height <= 0 or self.input_width % 32 or self.input_height % 32:
            raise ValueError(
                f"the input size must be a positive multiple of 32. got {self.input_width}x{self.input_height}"
            )
        if self.max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive. got {self.max_batch_size}")
        parameters: BottomUpParameters = DataclassInitializer.build(self.method.parameters_type, self.parameters)
        ModelRuntime.check(self, parameters.runtimes, self.triton_model_name, self.method.value)
        object.__setattr__(self, "method_parameters", parameters)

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

    def build(self, model_downloader: ModelDownloader | None = None) -> "BottomUpPoseEstimator":
        """
        Load the estimator of these settings, checking the intended use before anything is downloaded.

        Parameters
        ----------
        model_downloader : ModelDownloader | None
            Downloader with its hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

        Returns
        -------
        BottomUpPoseEstimator
            The estimator.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If a local graph does not exist.
        """
        graph, use_assessment = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=self.triton_model_name,
            model_downloader=ModelDownloader() if model_downloader is None else model_downloader,
            weights_license=self.weights_license,
            companions=(),
            open_local=lambda model: self.open_graph(model.directory, model.path.name),
        )
        return self.method_parameters.build_estimator(graph, use_assessment, self)
