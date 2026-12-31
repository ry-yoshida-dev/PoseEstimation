from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader

from .....weights import POSE_WEIGHTS
from ...settings import TopDownSettings
from .export import ExportedVitPoseModels
from .keypoint_decoder import VitPoseKeypointDecoder
from .parameters import VitPoseParameters

if TYPE_CHECKING:
    from .network import VitPoseNetwork


class VitPoseLoader:
    """
    Opens ViTPose for ``TopDownLoader``: a checkpoint run by PyTorch, or its export run by ONNX Runtime or Triton.
    """

    HEATMAP_STRIDE: ClassVar[int] = 4
    """Input pixels per heatmap pixel of the ViTPose decoders."""

    @classmethod
    def load(
        cls, settings: TopDownSettings, parameters: VitPoseParameters, model_downloader: ModelDownloader
    ) -> tuple[ModelRuntime, LicenseExpression]:
        """
        Open the model of the settings.

        Parameters
        ----------
        settings : TopDownSettings
            Settings with the ``vitpose`` backend.
        parameters : VitPoseParameters
            Their ``backend_parameters``.
        model_downloader : ModelDownloader
            Downloader with its cache, Hub settings and use policy.

        Returns
        -------
        tuple[ModelRuntime, LicenseExpression]
            The model from normalized crops to heatmaps, and the license of its weights.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist, or the directory holds no ViTPose export.
        ValueError
            If the settings do not describe the checkpoint or the export, or ``triton_model_name`` is given.
        """
        if settings.triton_model_name is not None:
            raise ValueError("ViTPose exports record their Triton model name; triton_model_name must be null.")
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            network: VitPoseNetwork = cls.load_network(settings, parameters, model_downloader)
            placement: TorchDevicePlacement = TorchDevicePlacement(
                settings.execution.device, settings.execution.precision
            )
            return (
                TorchModelRuntime(network, placement, (network.INPUT_NAME,), (VitPoseKeypointDecoder.OUTPUT_NAME,)),
                model_downloader.check_use(POSE_WEIGHTS, settings.weights),
            )
        cls._check_parameters(settings, parameters)
        directory: Path = Path(settings.weights.name).expanduser()
        exported_models: ExportedVitPoseModels = ExportedVitPoseModels.read(directory)
        if exported_models.expert is not parameters.expert:
            raise ValueError(
                f"{directory} was exported with the {exported_models.expert.value} expert, "
                + f"not {parameters.expert.value}."
            )
        if (exported_models.input_width, exported_models.input_height) != (settings.input_width, settings.input_height):
            raise ValueError(
                f"{directory} takes crops of {exported_models.input_width}x{exported_models.input_height}, "
                + f"not {settings.input_width}x{settings.input_height}."
            )
        return exported_models.open_model(directory, settings.execution, settings.weights, model_downloader)

    @classmethod
    def load_network(
        cls, settings: TopDownSettings, parameters: VitPoseParameters, model_downloader: ModelDownloader
    ) -> VitPoseNetwork:
        """
        Load a checkpoint with transformers, to run or to export it.

        Parameters
        ----------
        settings : TopDownSettings
            Settings with the ``vitpose`` backend.
        parameters : VitPoseParameters
            Their ``backend_parameters``.
        model_downloader : ModelDownloader
            Downloader with its cache, Hub settings and use policy.

        Returns
        -------
        VitPoseNetwork
            The network of the configured expert, on the CPU in ``float32``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights or their ``config.json`` do not exist.
        ValueError
            If local weights come without ``config_path`` or catalog weights with one, the expert or the checkpoint
            predicts another layout, the checkpoint takes crops of another size, or the DARK kernel is too wide for the
            heatmaps.
        """
        cls._check_parameters(settings, parameters)
        if parameters.config_path is None and settings.weights.name not in POSE_WEIGHTS:
            raise ValueError("ViTPose weights need their config.json; set config_path for local weights.")
        # Imported here because it loads transformers, which exports run without.
        from .network import VitPoseNetwork

        model: DownloadedModel = model_downloader.resolve(
            POSE_WEIGHTS,
            settings.weights,
            additional_files=() if parameters.config_path is None else (parameters.config_path,),
        )
        network: VitPoseNetwork = VitPoseNetwork.load(
            model.weights_path, model.additional_file_paths[0], parameters.expert.dataset_index
        )
        expected: int = settings.layout.layout.size
        if network.keypoint_count != expected:
            raise ValueError(
                f"the checkpoint predicts {network.keypoint_count} keypoints, "
                + f"not the {expected} of {settings.layout.value}."
            )
        if network.input_size != (settings.input_width, settings.input_height):
            raise ValueError(
                f"the checkpoint takes crops of {network.input_size[0]}x{network.input_size[1]}, "
                + f"not {settings.input_width}x{settings.input_height}."
            )
        return network

    @classmethod
    def _check_parameters(cls, settings: TopDownSettings, parameters: VitPoseParameters) -> None:
        predicted: str = parameters.expert.layout.value
        if parameters.expert.layout is not settings.layout:
            raise ValueError(f"the {parameters.expert.value} expert predicts {predicted}, not {settings.layout.value}.")
        # The refiner reflects heatmaps at their borders, which needs them wider than half its kernel.
        shorter_side: int = min(settings.input_width, settings.input_height) // cls.HEATMAP_STRIDE
        if parameters.dark_kernel_size is not None and parameters.dark_kernel_size // 2 >= shorter_side:
            raise ValueError(
                f"dark_kernel_size {parameters.dark_kernel_size} is too wide for crops of "
                + f"{settings.input_width}x{settings.input_height}, whose heatmaps are {shorter_side} pixels on the "
                + "shorter side."
            )
