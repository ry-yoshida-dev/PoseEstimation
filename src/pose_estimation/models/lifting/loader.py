from __future__ import annotations

from pathlib import Path

from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader
from model_loader import StateDictLoader

from ...weights import POSE_WEIGHTS
from .export import ExportedMotionBertModels
from .lifter import MotionBertLifter
from .network import DSTformer
from .settings import LifterSettings


class LifterLoader:
    """
    Loads the MotionBERT lifter of its settings: a checkpoint run by PyTorch, or its export by ONNX Runtime or Triton.
    """

    @classmethod
    def load(cls, settings: LifterSettings, model_downloader: ModelDownloader | None = None) -> MotionBertLifter:
        """
        Load a lifter, checking the intended use before anything is downloaded.

        Parameters
        ----------
        settings : LifterSettings
            Weights, network and how the lifter runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

        Returns
        -------
        MotionBertLifter
            The lifter.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match the architecture of the parameters.
        FileNotFoundError
            If local weights do not exist, or the export directory has no record.
        ValueError
            If the export was made for another runtime, or from a network of another architecture, or a license is given
            for catalog weights.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            network: DSTformer = cls.load_network(settings, downloader)
            placement: TorchDevicePlacement = TorchDevicePlacement(
                settings.execution.device, settings.execution.precision
            )
            model: ModelRuntime = TorchModelRuntime(network, placement, (network.INPUT_NAME,), (network.OUTPUT_NAME,))
            license: LicenseExpression = downloader.check_use(POSE_WEIGHTS, settings.weights)
            return MotionBertLifter(settings=settings, model=model, license=license)
        directory: Path = Path(settings.weights.name).expanduser()
        exported_models: ExportedMotionBertModels = ExportedMotionBertModels.read(directory)
        if exported_models.architecture != settings.parameters.architecture:
            raise ValueError(
                f"{directory} was exported with {exported_models.architecture}, not {settings.parameters.architecture}."
            )
        model, license = exported_models.open_model(directory, settings.execution, settings.weights, downloader)
        return MotionBertLifter(settings=settings, model=model, license=license)

    @staticmethod
    def load_network(settings: LifterSettings, model_downloader: ModelDownloader) -> DSTformer:
        """
        Load a checkpoint strictly, to run or to export it.

        Parameters
        ----------
        settings : LifterSettings
            Weights and network.
        model_downloader : ModelDownloader
            Downloader with its cache, Hub settings and use policy.

        Returns
        -------
        DSTformer
            The network, on the CPU in evaluation mode.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match the architecture of the parameters.
        """
        model: DownloadedModel = model_downloader.resolve(POSE_WEIGHTS, settings.weights)
        network: DSTformer = DSTformer(settings.parameters.architecture)
        checkpoint: StateDictLoader = StateDictLoader(state_key="model_pos", is_state_key_required=True)
        network.load_state_dict(checkpoint.load(model.weights_path), strict=True)
        return network.eval()
