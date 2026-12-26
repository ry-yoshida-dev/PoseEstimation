from __future__ import annotations

from pathlib import Path

from license_kit import LicenseExpression, UseAssessment
from model_downloader import DownloadedModel, ModelDownloader

from .pose_weights_catalog import PoseWeightsCatalog
from .resolved_weights import ResolvedWeights


class WeightsResolver:
    """
    Resolution of weights to local files.

    Turns the ``weights`` of estimator settings into local files: catalog names are downloaded and checked by
    ModelDownloader, anything else is a local file.
    """

    @staticmethod
    def resolve(
        weights: str,
        model_downloader: ModelDownloader,
        companions: tuple[str, ...] = (),
        licensing: LicenseExpression | None = None,
    ) -> ResolvedWeights:
        """
        Obtain the files of weights.

        A catalog name is checked against the downloader's use policy before anything is downloaded, then downloaded,
        verified against its digest and, for pickles, scanned. A local file is checked against the use policy with
        ``licensing``, which must then be given, since nothing is known about its license.

        Parameters
        ----------
        weights : str
            Catalog name of ``PoseWeightsCatalog``, or path of a local weight file.
        model_downloader : ModelDownloader
            Downloader with its cache, hub settings, format policy and use policy.
        companions : tuple[str, ...]
            Paths of the companion files of a local weight file, such as a transformers ``config.json``.
        licensing : LicenseExpression | None
            Licensing of a local weight file, checked against the use policy.

        Returns
        -------
        ResolvedWeights
            Local files and the assessment of their use.

        Raises
        ------
        FileNotFoundError
            If ``weights`` is neither a catalog name nor an existing file, or a companion does not exist.
        ValueError
            If a local file is given with a use policy but without ``licensing``.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if PoseWeightsCatalog.contains(weights):
            downloaded: DownloadedModel = model_downloader.download(PoseWeightsCatalog.get(weights))
            return ResolvedWeights(
                path=downloaded.path,
                companion_paths=downloaded.companion_paths,
                weights=downloaded.weights,
                assessment=downloaded.assessment,
            )
        path: Path = Path(weights).expanduser()
        companion_paths: tuple[Path, ...] = tuple(Path(companion).expanduser() for companion in companions)
        for file in (path, *companion_paths):
            if not file.is_file():
                raise FileNotFoundError(f"{file} is neither a weights name of the catalog nor a file.")
        assessment: UseAssessment | None = None
        if model_downloader.use_policy is not None:
            if licensing is None:
                raise ValueError(f"the licensing of the local weights {path} must be given to check the use policy.")
            assessment = model_downloader.use_policy.check(licensing, path.name)
        return ResolvedWeights(path=path, companion_paths=companion_paths, weights=None, assessment=assessment)

    @staticmethod
    def assess(
        weights: str, model_downloader: ModelDownloader, licensing: LicenseExpression | None = None
    ) -> UseAssessment | None:
        """
        Check the intended use of weights that run elsewhere, such as on a Triton server, without downloading them.

        Parameters
        ----------
        weights : str
            Catalog name, or any other name for weights the catalog does not know.
        model_downloader : ModelDownloader
            Downloader whose use policy is checked.
        licensing : LicenseExpression | None
            Licensing of weights the catalog does not know.

        Returns
        -------
        UseAssessment | None
            The assessment, or None without a use policy.

        Raises
        ------
        ValueError
            If unknown weights are checked against a use policy without ``licensing``.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if model_downloader.use_policy is None:
            return None
        if PoseWeightsCatalog.contains(weights):
            return model_downloader.use_policy.check(PoseWeightsCatalog.get(weights).license, weights)
        if licensing is None:
            raise ValueError(f"the licensing of {weights} must be given to check the use policy.")
        return model_downloader.use_policy.check(licensing, weights)
