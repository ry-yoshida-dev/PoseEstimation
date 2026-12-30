from __future__ import annotations

from inference_engine import ModelRuntime
from license_kit import LicenseExpression
from model_downloader import ModelDownloader

from ...weights import POSE_WEIGHTS
from ..published_onnx_loader import PublishedOnnxModelLoader
from .backends.keypoint_decoder import KeypointDecoder
from .backends.rtmpose import RtmPoseParameters
from .backends.rtmpose.keypoint_decoder import RtmPoseKeypointDecoder
from .backends.rtmw3d import Rtmw3dParameters
from .backends.rtmw3d.keypoint_decoder import Rtmw3dKeypointDecoder
from .backends.rtmw3d.loader import Rtmw3dLoader
from .backends.vitpose import VitPoseParameters
from .backends.vitpose.keypoint_decoder import VitPoseKeypointDecoder
from .backends.vitpose.loader import VitPoseLoader
from .estimator import TopDownPoseEstimator
from .settings import TopDownSettings


class TopDownLoader:
    """
    Loads the top-down estimator of its settings, with the model and the output decoder of its backend.
    """

    @staticmethod
    def load(settings: TopDownSettings, model_downloader: ModelDownloader | None = None) -> TopDownPoseEstimator:
        """
        Load an estimator.

        The settings are checked against their backend, then the intended use against the licensing of the weights,
        both before anything is downloaded. Catalog weights are verified against their digests.

        Parameters
        ----------
        settings : TopDownSettings
            Backend, weights, input and how the estimator runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

        Returns
        -------
        TopDownPoseEstimator
            The estimator.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist, or the export directory has no record.
        ValueError
            If the backend does not run with ``execution.runtime``, ``triton_model_name`` is missing or not used, the
            weights or the export do not match the settings, or a license is given for catalog weights.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        model: ModelRuntime
        license: LicenseExpression
        decoder: KeypointDecoder
        match settings.backend_parameters:
            case VitPoseParameters() as parameters:
                model, license = VitPoseLoader.load(settings, parameters, downloader)
                decoder = VitPoseKeypointDecoder(parameters)
            case RtmPoseParameters() as parameters:
                license = downloader.check_use(POSE_WEIGHTS, settings.weights)
                model = PublishedOnnxModelLoader.load(
                    settings.weights, settings.triton_model_name, settings.execution, downloader
                )
                decoder = RtmPoseKeypointDecoder(settings.input_width, settings.input_height, parameters)
            case Rtmw3dParameters() as parameters:
                depth_decoder: Rtmw3dKeypointDecoder = Rtmw3dKeypointDecoder(
                    settings.input_width, settings.input_height, parameters
                )
                model, license = Rtmw3dLoader.load(settings, parameters, depth_decoder, downloader)
                decoder = depth_decoder
        return TopDownPoseEstimator(settings=settings, model=model, decoder=decoder, license=license)
