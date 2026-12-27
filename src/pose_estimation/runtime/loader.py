from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings
from license_kit import License, UseAssessment
from model_downloader import DownloadedModel, ModelDownloader

from ..weights import POSE_WEIGHTS
from .manifest import PoseExportManifest


class ModelRuntime:
    """
    Checks the runtime and loads the weights of a pose model, for the settings of all three kinds of models.

    A model supports some of the runtimes of ``RuntimeSettings``. Weights are resolved to local files (downloaded and
    verified for catalog names) and opened by the model's own loader. A published ONNX graph can instead be called on a
    Triton server under ``triton_model_name``, its weights then only being assessed for the intended use. A PyTorch
    checkpoint runs with ``onnx`` and ``triton`` from the export directory ``weights`` names, whose
    ``PoseExportManifest`` says which graph to open and which weights to assess.
    """

    @staticmethod
    def check_weights(weights: str, weights_license: License | None) -> None:
        """
        Check the weights a settings section names, with the license it declares for local weights.

        Parameters
        ----------
        weights : str
            Catalog name or local path of the weights.
        weights_license : License | None
            License of local weights; catalog weights declare their own.

        Raises
        ------
        ValueError
            If ``weights`` is blank, or a license is given for catalog weights.
        """
        if not weights.strip():
            raise ValueError("weights must not be blank.")
        if weights_license is not None and weights in POSE_WEIGHTS:
            raise ValueError(
                f"{weights} is catalog weights, which declare their own licensing; weights_license is for local ones."
            )

    @staticmethod
    def check(
        settings: RuntimeSettings, runtimes: frozenset[RuntimeKind], triton_model_name: str | None, model: str
    ) -> None:
        """
        Check that a model runs with the configured runtime.

        Parameters
        ----------
        settings : RuntimeSettings
            Settings naming the runtime.
        runtimes : frozenset[RuntimeKind]
            Runtimes the model supports. A model that runs with ``pytorch`` runs with the others from its export.
        triton_model_name : str | None
            Name of the model on the Triton server; the export of a model records it instead.
        model : str
            Name of the model for error messages.

        Raises
        ------
        ValueError
            If the model does not support the runtime, or with ``triton``, ``triton_model_name`` is missing for a
            published graph or given for an export.
        """
        if settings.runtime not in runtimes:
            supported: str = " or ".join(sorted(runtime.value for runtime in runtimes))
            raise ValueError(f"{model} runs with the {supported} runtime. got {settings.runtime.value}")
        if settings.runtime is not RuntimeKind.TRITON:
            return
        is_exported: bool = RuntimeKind.PYTORCH in runtimes
        if is_exported and triton_model_name is not None:
            raise ValueError(f"a {model} export records its Triton model name; triton_model_name must be null.")
        if not is_exported and triton_model_name is None:
            raise ValueError("the triton runtime needs triton_model_name.")

    @staticmethod
    def load(
        settings: RuntimeSettings,
        *,
        weights: str,
        triton_model_name: str | None,
        model_downloader: ModelDownloader,
        weights_license: License | None,
        companions: tuple[str, ...],
        open_local: Callable[[DownloadedModel], GraphRuntime],
        manifest: PoseExportManifest | None = None,
    ) -> tuple[GraphRuntime, UseAssessment | None]:
        """
        Open the graph of a model with the configured runtime, checking the intended use before anything is fetched.

        ``weights`` names ``POSE_WEIGHTS`` weights, downloaded and verified, or local weights, assessed against
        ``weights_license``, or against ``license_kit.UNDECLARED_LICENSE`` when none is declared, so that a use
        needing any permission is accepted only when the use policy accepts unspecified uses.

        Parameters
        ----------
        settings : RuntimeSettings
            Device, precision and runtime.
        weights : str
            Catalog name or local path of the weights, or the export directory of ``manifest``; with ``triton`` and no
            manifest, used for the use assessment only.
        triton_model_name : str | None
            Name of the model on the Triton server.
        model_downloader : ModelDownloader
            Downloader with its cache, hub settings and use policy.
        weights_license : License | None
            License of local weights, or of the local weights an export was made from; None assesses them as
            undeclared.
        companions : tuple[str, ...]
            Companion files of local weights, such as a transformers ``config.json``.
        open_local : Callable[[DownloadedModel], GraphRuntime]
            Loader of the local files.
        manifest : PoseExportManifest | None
            Manifest of the export directory ``weights``, whose graph is opened and whose ``source_weights`` are
            assessed; None when ``weights`` is not an export.

        Returns
        -------
        tuple[GraphRuntime, UseAssessment | None]
            The graph, and the use assessment, or None without a use policy.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        ValueError
            If a license or companions are given for catalog weights, which declare their own, or the export was made
            for another runtime.
        """
        assessment: UseAssessment | None
        if manifest is not None:
            if manifest.runtime is not settings.runtime:
                raise ValueError(
                    f"{weights} was exported for runtime {manifest.runtime.value}, not {settings.runtime.value}; "
                    + "export the checkpoint again for this runtime."
                )
            assessment = model_downloader.assess(POSE_WEIGHTS, manifest.source_weights, licensing=weights_license)
            return settings.open_graph(Path(weights).expanduser(), manifest.graph), assessment
        if settings.runtime is RuntimeKind.TRITON:
            assessment = model_downloader.assess(POSE_WEIGHTS, weights, licensing=weights_license)
            return settings.open_graph(Path(), str(triton_model_name)), assessment
        model: DownloadedModel = model_downloader.resolve(
            POSE_WEIGHTS, weights, licensing=weights_license, companions=companions
        )
        return open_local(model), model.assessment
