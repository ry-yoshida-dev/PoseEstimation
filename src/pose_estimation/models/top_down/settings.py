from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeKind, RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from ...input_sampling import PixelNormalization
from ...keypoints import BodyPart, KeypointLayout, StandardLayout
from ...runtime import ModelRuntime, PoseExportManifest
from .backends.backend import TopDownBackend
from .backends.parameters import TopDownParameters
from .crop_settings import CropSettings

if TYPE_CHECKING:
    from .estimator import TopDownPoseEstimator


@dataclass(frozen=True, kw_only=True)
class TopDownSettings(RuntimeSettings):
    """
    Everything needed to load and run a top-down estimator: the ``top_down`` section of a configuration.

    ``backend`` names the model family and ``parameters`` holds the fields of that backend's parameter dataclass only
    (``VitPoseParameters`` or ``RtmPoseParameters``), built by ``DataclassInitializer`` and validated on construction
    into ``backend_parameters``; missing fields take their defaults, and two settings are equal when they build equal
    parameters and agree on every other field. The other fields are shared by every backend. ``device``, ``precision``,
    ``runtime``, ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are those of InferenceEngine's
    ``RuntimeSettings``, inherited so that they sit in the section itself: ViTPose runs with ``pytorch``, or once
    ``VitPoseExporter`` has exported it with ``onnx`` or ``triton``, as RTMPose does. The presets under
    ``config/top_down/<backend>/`` write every field.

    Attributes
    ----------
    backend : TopDownBackend
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass, as the section writes them; not compared.
    weights : str
        Name of ``POSE_WEIGHTS`` weights, or path of a local file: a ``model.safetensors`` for ViTPose (with
        ``parameters.config_path``), an ``.onnx`` graph for RTMPose, which ``runtime`` ``triton`` uses
        for licensing only. The export directory for ViTPose with ``onnx`` or ``triton``.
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
    max_batch_size : int
        Most crops per model call, mirrored ones included; persons of all images are batched together.
    triton_model_name : str | None
        Name of the RTMPose model on the Triton server for ``runtime`` ``triton``; ViTPose exports record theirs.
    weights_license : License | None
        License of local weights, written by its SPDX identifier, e.g. ``Apache-2.0``; None checks them as
        undeclared. Catalog weights declare their own, so it must be None for them. For an export, it applies to the
        weights the export was made from.
    backend_parameters : TopDownParameters
        The backend's parameter dataclass built from ``parameters``, compared in their place; not a section field.

    Raises
    ------
    ValueError
        If the parameters are invalid for the backend or do not predict ``layout``, ``body_parts`` holds an unknown name
        or a part ``layout`` does not define, a size or the batch size is not positive, ``weights`` is blank,
        ``weights_license`` is given for catalog weights, the backend does not run with ``runtime``, or a field of
        ``RuntimeSettings`` is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    backend: TopDownBackend
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: str
    layout: StandardLayout
    body_parts: tuple[str, ...] = ()
    input_width: int
    input_height: int
    cropping: CropSettings = field(default_factory=CropSettings)
    pixels: PixelNormalization = field(default_factory=PixelNormalization)
    is_flip_test: bool = False
    max_batch_size: int = 64
    triton_model_name: str | None = None
    weights_license: License | None = None
    backend_parameters: TopDownParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        _ = self.output_layout  # Reports unknown or unsupported body parts.
        ModelRuntime.check_weights(self.weights, self.weights_license)
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(f"the input size must be positive. got {self.input_width}x{self.input_height}")
        if self.max_batch_size < (2 if self.is_flip_test else 1):
            raise ValueError(f"max_batch_size is too small. got {self.max_batch_size}")
        parameters: TopDownParameters = DataclassInitializer.build(self.backend.parameters_type, self.parameters)
        parameters.check_layout(self.layout)
        ModelRuntime.check(self, parameters.runtimes, self.triton_model_name, self.backend.value)
        object.__setattr__(self, "backend_parameters", parameters)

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

    def build(self, model_downloader: ModelDownloader | None = None) -> "TopDownPoseEstimator":
        """
        Load the estimator of these settings.

        The intended use is checked against the licensing of the weights (the weights license combined with the terms
        of their training data) before anything is downloaded; catalog weights are verified against their digests.

        Parameters
        ----------
        model_downloader : ModelDownloader | None
            Downloader with its hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

        Returns
        -------
        TopDownPoseEstimator
            The estimator, whose ``use_assessment`` lists what the use requires, such as attribution.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist, or the export directory has no manifest.
        ValueError
            If the export was made for another runtime, or the settings do not describe the exported model.
        """
        from .estimator import TopDownPoseEstimator

        parameters: TopDownParameters = self.backend_parameters
        manifest: PoseExportManifest | None = None
        if self.runtime is not RuntimeKind.PYTORCH:
            manifest = parameters.read_export(
                Path(self.weights).expanduser(), self.layout, self.input_width, self.input_height
            )
        graph, use_assessment = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=self.triton_model_name,
            model_downloader=ModelDownloader() if model_downloader is None else model_downloader,
            weights_license=self.weights_license,
            companions=parameters.companions,
            open_local=lambda model: parameters.open_graph(model, self, self.layout),
            manifest=manifest,
        )
        return TopDownPoseEstimator(
            graph=graph,
            decoder=parameters.build_decoder(self.input_width, self.input_height),
            layout=self.output_layout,
            input_width=self.input_width,
            input_height=self.input_height,
            normalization=self.pixels,
            cropping=self.cropping,
            is_flip_test=self.is_flip_test,
            max_batch_size=self.max_batch_size,
            use_assessment=use_assessment,
        )
