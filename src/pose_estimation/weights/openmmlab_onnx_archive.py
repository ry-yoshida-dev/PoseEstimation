from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from file_downloader import ArchiveFormat, ArchiveMember, RemoteFile, UrlSource
from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

from ..licensing import TrainingData


@dataclass(frozen=True, kw_only=True)
class OpenMmlabOnnxArchive:
    """
    An ONNX graph OpenMMLab publishes inside an mmdeploy SDK archive (``onnx_sdk`` zip), as a ``ModelWeights``.

    Every archive holds ``end2end.onnx`` exported by mmdeploy with a dynamic batch axis, next to the SDK's
    ``pipeline.json``, ``deploy.json`` and ``detail.json``; the RTMPose v1 archives nest it in
    ``20230831/rtmpose_onnx/<archive>/``. The weights are released with mmpose under Apache-2.0.

    Attributes
    ----------
    name : str
        Catalog name of the weights.
    project : str
        Folder of ``https://download.openmmlab.com/mmpose/v1/projects/``: ``rtmposev1``, ``rtmw`` or ``rtmo``.
    archive : str
        Archive file name without ``.zip``.
    is_nested : bool
        Whether the graph sits in the ``20230831/rtmpose_onnx/<archive>/`` folder of the archive.
    size_bytes : int
        Size of the archive.
    sha256 : str
        Digest of the archive.
    datasets : tuple[DatasetTerms, ...]
        Training datasets, pre-training included.
    origin : WorkOrigin
        Authors, project and paper.
    nms_score_threshold : float | None
        Score threshold of the non-maximum suppression inside the graph (``detail.json``
        ``codebase_config.post_processing.score_threshold``), below which the graph pads its output with filler rows;
        None for graphs without suppression, the top-down ones.
    """

    BASE_URL: ClassVar[str] = "https://download.openmmlab.com/mmpose/v1/projects"
    GRAPH: ClassVar[str] = "end2end.onnx"

    name: str
    project: str
    archive: str
    is_nested: bool
    size_bytes: int
    sha256: str
    datasets: tuple[DatasetTerms, ...]
    origin: WorkOrigin
    nms_score_threshold: float | None = None

    def to_weights(self) -> ModelWeights:
        """
        Declare the archive as model weights.

        Returns
        -------
        ModelWeights
            ONNX weights taken out of the verified archive.
        """
        member: str = f"20230831/rtmpose_onnx/{self.archive}/{self.GRAPH}" if self.is_nested else self.GRAPH
        return ModelWeights(
            name=self.name,
            file=RemoteFile(
                filename=f"{self.archive}.zip",
                sources=(UrlSource(url=f"{self.BASE_URL}/{self.project}/onnx_sdk/{self.archive}.zip"),),
                sha256=self.sha256,
                size_bytes=self.size_bytes,
                archive_member=ArchiveMember(path=member, archive_format=ArchiveFormat.ZIP),
            ),
            weight_format=WeightFormat.ONNX,
            license=TrainingData.licensing(License.APACHE_2_0.definition, self.datasets),
            origin=self.origin,
        )
