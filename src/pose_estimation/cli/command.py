import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TextIO

import numpy as np
from array_type import FloatArray, IndexArray
from geometry import Box2DFormat, Boxes2D
from hugging_face_account import HubSettings
from image_container import ArrayImageContainer, ChannelOrder
from inference_engine import Device, Precision
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from ..images import RgbConversion
from ..models.bottom_up.method import BottomUpMethod
from ..models.bottom_up.settings import BottomUpSettings
from ..models.top_down.method import TopDownMethod
from ..models.top_down.settings import TopDownSettings
from ..pose_config import PoseConfig
from ..poses import PackedPoseBatch
from ..presets import BOTTOM_UP_PRESETS, TOP_DOWN_PRESETS
from .box_files import BoxFiles
from .image_boxes import ImageBoxes
from .image_files import ImageFiles

if TYPE_CHECKING:
    from ..models.bottom_up import BottomUpPoseEstimator
    from ..models.top_down import TopDownPoseEstimator
    from ..visualization import PoseVisualizer


class EstimateCommand:
    """
    The ``pose-estimate`` command: estimates the 2D poses of persons in image files and directories.

    The estimator comes from a packaged preset (``--preset top_down/rtmpose/m_body7_256x192`` or ``--preset
    bottom_up/rtmo/m_body7_640x640``) or from a YAML file holding a ``top_down`` or ``bottom_up`` section and optionally
    ``model_downloader``, ``use_policy`` and ``visualizer`` sections (``--config``, read by ``PoseConfig.from_config``);
    the other options override it. A top-down estimator needs person boxes: ``--boxes-directory`` holds one
    ``<stem>.json`` per image in the format ``object-detect`` writes, with its ``box_format``. A bottom-up estimator
    finds the persons itself. Images are estimated ``--images-per-batch`` at a time, all their persons in one batched
    call. Each image gets ``<stem>.json`` in the output directory with the layout, the keypoint names
    (those of ``--body-parts`` when given) and every person's XYXY box, score and keypoints in image pixels
    (pixel-center origin; null where a keypoint is not found), and, with ``--drawing-directory``, ``<stem>.png`` with
    the drawn poses. Invalid arguments are reported before any model is loaded.

    Installed as the ``pose-estimate`` script.
    """

    PRESET_SEPARATOR: ClassVar[str] = "/"

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Run the command, printing results to standard output and warnings to standard error.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.
        """
        cls.run(sys.argv[1:] if arguments is None else arguments, sys.stdout, sys.stderr)

    @classmethod
    def run(cls, arguments: Sequence[str], output: TextIO, warnings: TextIO) -> None:
        """
        Parse the arguments, estimate the poses of every image and write the files of each one.

        Parameters
        ----------
        arguments : Sequence[str]
            Command-line arguments without the program name.
        output : TextIO
            Stream one summary line per image is written to.
        warnings : TextIO
            Stream skipped image files are reported on.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing path, an unknown preset or invalid settings.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.list_presets:
            cls._write_presets(output)
            return
        if not namespace.images or namespace.output_directory is None:
            parser.error("images and --output-directory are required.")
        if namespace.images_per_batch < 1:
            parser.error("--images-per-batch must be at least 1.")
        try:
            image_paths: list[Path] = ImageFiles.find([Path(path) for path in namespace.images], namespace.recursive)
            cls._validate_output_names(image_paths)
            config: PoseConfig = cls._config(parser, namespace)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error.args[0]) if error.args else repr(error))
        if config.top_down is not None and namespace.boxes_directory is None:
            parser.error("a top-down estimator needs --boxes-directory.")
        visualizer: PoseVisualizer | None = None
        drawing_directory: Path | None = namespace.drawing_directory
        if drawing_directory is not None:
            visualizer = cls._visualizer(config)
            drawing_directory.mkdir(parents=True, exist_ok=True)
        output_directory: Path = namespace.output_directory
        output_directory.mkdir(parents=True, exist_ok=True)
        estimator: TopDownPoseEstimator | BottomUpPoseEstimator
        if config.top_down is not None:
            estimator = config.top_down.build(config.model_downloader)
        elif config.bottom_up is not None:
            estimator = config.bottom_up.build(config.model_downloader)
        else:
            parser.error("the configuration has no top_down or bottom_up section.")
        skipped: int = 0
        for start in range(0, len(image_paths), namespace.images_per_batch):
            chunk: list[Path] = image_paths[start : start + namespace.images_per_batch]
            paths: list[Path] = []
            images: list[ArrayImageContainer] = []
            for path in chunk:
                image: ArrayImageContainer | None = cls._load(path, warnings)
                if image is not None:
                    paths.append(path)
                    images.append(image)
            skipped += len(chunk) - len(paths)
            if not images:
                continue
            poses: PackedPoseBatch = cls._estimate(estimator, images, paths, namespace)
            for index, path in enumerate(paths):
                document: dict[str, object] = cls._document(path, poses, index)
                text: str = json.dumps(document, indent=2, ensure_ascii=False)
                (output_directory / f"{path.stem}.json").write_text(text + "\n", encoding="utf-8")
                if visualizer is not None and drawing_directory is not None:
                    drawing: Image.Image = visualizer.draw(Image.fromarray(images[index].value), poses.image(index))
                    drawing.save(drawing_directory / f"{path.stem}.png")
            counts: list[int] = poses.person_counts.tolist()
            output.write("".join(f"{path}: {count} persons\n" for path, count in zip(paths, counts, strict=True)))
            output.flush()
        if skipped:
            warnings.write(f"skipped {skipped} of {len(image_paths)} image files.\n")

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="pose-estimate", description="Estimate 2D human poses in images with a top-down or bottom-up model."
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument("--output-directory", type=Path, help="directory receiving <stem>.json")
        parser.add_argument("--drawing-directory", type=Path, help="directory receiving <stem>.png with drawn poses")
        parser.add_argument("--recursive", action="store_true", help="search sub-directories too")
        parser.add_argument(
            "--preset", help="packaged preset as group/method/name, e.g. top_down/rtmpose/m_body7_256x192"
        )
        parser.add_argument("--config", type=Path, help="YAML file with a top_down or bottom_up section")
        parser.add_argument("--boxes-directory", type=Path, help="<stem>.json person boxes of a top-down estimator")
        parser.add_argument(
            "--box-classes", nargs="*", default=["person"], help="detection classes kept as persons; none keeps all"
        )
        parser.add_argument("--min-box-score", type=float, default=0.0, help="lowest detection confidence kept")
        parser.add_argument(
            "--body-parts",
            nargs="*",
            metavar="PART",
            help="body parts kept in the results, e.g. face right_hand; none keeps every keypoint",
        )
        parser.add_argument("--images-per-batch", type=int, default=8, help="images estimated together")
        parser.add_argument("--max-batch-size", type=int, help="most crops or images per model call")
        parser.add_argument("--flip-test", action=argparse.BooleanOptionalAction, help="average mirrored crops")
        parser.add_argument("--device", type=Device, choices=list(Device))
        parser.add_argument("--precision", type=Precision, choices=list(Precision))
        parser.add_argument("--hub-cache-directory", type=Path, help="Hugging Face cache; omitted uses HF_HUB_CACHE")
        parser.add_argument("--offline", action="store_true", help="load weights from the caches only")
        parser.add_argument("--list-presets", action="store_true", help="print the packaged presets and exit")
        return parser

    @classmethod
    def _config(cls, parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> PoseConfig:
        if (namespace.preset is None) == (namespace.config is None):
            parser.error("exactly one of --preset or --config is required.")
        config: PoseConfig
        if namespace.preset is not None:
            group, _, rest = str(namespace.preset).partition(cls.PRESET_SEPARATOR)
            method, _, name = rest.partition(cls.PRESET_SEPARATOR)
            if group == TOP_DOWN_PRESETS.group and method in {member.value for member in TopDownMethod}:
                config = PoseConfig(top_down=TOP_DOWN_PRESETS.load(TopDownMethod(method), name))
            elif group == BOTTOM_UP_PRESETS.group and method in {member.value for member in BottomUpMethod}:
                config = PoseConfig(bottom_up=BOTTOM_UP_PRESETS.load(BottomUpMethod(method), name))
            else:
                raise KeyError(f"{group}/{method} is not a 2D estimator method; see --list-presets.")
        else:
            if not namespace.config.is_file():
                raise FileNotFoundError(f"no config file at {namespace.config}")
            loaded: object = OmegaConf.load(namespace.config)
            if not isinstance(loaded, DictConfig):
                raise TypeError(f"{namespace.config} must hold a mapping.")
            config = PoseConfig.from_config(loaded)
        if config.top_down is None and config.bottom_up is None:
            raise ValueError("the configuration has no top_down or bottom_up section.")
        hub: HubSettings = config.model_downloader.hub_settings
        model_downloader: ModelDownloader = replace(
            config.model_downloader,
            hub_settings=replace(
                hub,
                cache_directory=hub.cache_directory
                if namespace.hub_cache_directory is None
                else str(namespace.hub_cache_directory),
                is_offline=hub.is_offline or bool(namespace.offline),
            ),
        )
        if config.top_down is not None:
            return replace(
                config, top_down=cls._top_down(config.top_down, namespace), model_downloader=model_downloader
            )
        if config.bottom_up is None:
            raise ValueError("the configuration has no top_down or bottom_up section.")
        return replace(config, bottom_up=cls._bottom_up(config.bottom_up, namespace), model_downloader=model_downloader)

    @staticmethod
    def _top_down(settings: TopDownSettings, namespace: argparse.Namespace) -> TopDownSettings:
        return replace(
            settings,
            body_parts=settings.body_parts if namespace.body_parts is None else tuple(namespace.body_parts),
            is_flip_test=settings.is_flip_test if namespace.flip_test is None else bool(namespace.flip_test),
            max_batch_size=settings.max_batch_size if namespace.max_batch_size is None else namespace.max_batch_size,
            device=settings.device if namespace.device is None else namespace.device,
            precision=settings.precision if namespace.precision is None else namespace.precision,
        )

    @staticmethod
    def _bottom_up(settings: BottomUpSettings, namespace: argparse.Namespace) -> BottomUpSettings:
        if namespace.flip_test is not None:
            raise ValueError("--flip-test applies to top-down estimators only.")
        return replace(
            settings,
            body_parts=settings.body_parts if namespace.body_parts is None else tuple(namespace.body_parts),
            max_batch_size=settings.max_batch_size if namespace.max_batch_size is None else namespace.max_batch_size,
            device=settings.device if namespace.device is None else namespace.device,
            precision=settings.precision if namespace.precision is None else namespace.precision,
        )

    @staticmethod
    def _visualizer(config: PoseConfig) -> "PoseVisualizer":
        if config.visualizer is not None:
            return config.build_visualizer()
        from ..visualization import PoseStyle, PoseVisualizer

        return PoseVisualizer(PoseStyle(is_box_drawn=True))

    @staticmethod
    def _load(path: Path, warnings: TextIO) -> ArrayImageContainer | None:
        # One unusable file must not stop a run over a whole directory: it is reported and skipped. The RGB array is
        # converted once and handed to the estimator and the visualizer as it is.
        try:
            return ArrayImageContainer(
                value=RgbConversion.to_array(ImageFiles.load(path)), channel_order=ChannelOrder.RGB
            )
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            warnings.write(f"skipping {path}: {error}\n")
            return None

    @staticmethod
    def _estimate(
        estimator: "TopDownPoseEstimator | BottomUpPoseEstimator",
        images: Sequence[ArrayImageContainer],
        paths: Sequence[Path],
        namespace: argparse.Namespace,
    ) -> PackedPoseBatch:
        from ..models.top_down import TopDownPoseEstimator

        if not isinstance(estimator, TopDownPoseEstimator):
            return estimator.estimate_images(images)
        # Every image's boxes are converted to XYXY and packed, so all persons of the mini-batch share one call.
        files: list[ImageBoxes] = [
            BoxFiles.read(
                namespace.boxes_directory / f"{path.stem}.json", namespace.box_classes, namespace.min_box_score
            )
            for path in paths
        ]
        values: FloatArray = np.concatenate(
            [
                np.asarray(Boxes2D.register(file.values, file.box_format).to_format(Box2DFormat.XYXY), dtype=np.float64)
                for file in files
            ]
        ).reshape(-1, 4)
        counts: IndexArray = np.asarray([file.values.shape[0] for file in files], dtype=np.int64)
        offsets: IndexArray = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(counts)])
        scores: FloatArray = np.concatenate([file.scores for file in files])
        return estimator.estimate_boxes(
            images, Boxes2D.register(values, Box2DFormat.XYXY), offsets=offsets, box_scores=scores
        )

    @staticmethod
    def _validate_output_names(image_paths: Sequence[Path]) -> None:
        stem_counts: Counter[str] = Counter(path.stem for path in image_paths)
        repeated_stems: list[str] = sorted(stem for stem, count in stem_counts.items() if count > 1)
        if repeated_stems:
            raise ValueError(f"images would overwrite each other's output, sharing the names {repeated_stems}.")

    @staticmethod
    def _document(path: Path, poses: PackedPoseBatch, index: int) -> dict[str, object]:
        start, stop = int(poses.offsets[index]), int(poses.offsets[index + 1])
        width, height = (float(value) for value in poses.image_sizes[index])
        boxes: FloatArray | None = poses.boxes
        person_scores: FloatArray | None = poses.person_scores

        def number(value: float) -> float | None:
            return None if math.isnan(value) else value

        return {
            "image": str(path),
            "width": width,
            "height": height,
            "layout": poses.layout.name,
            "keypoint_names": list(poses.layout.names),
            "box_format": Box2DFormat.XYXY.value,
            "pixel_origin": poses.pixel_origin.value,
            "persons": [
                {
                    "box": None if boxes is None else [number(value) for value in boxes[row].tolist()],
                    "score": None if person_scores is None else number(float(person_scores[row])),
                    "keypoints": [
                        [number(x), number(y)] if is_valid else None
                        for (x, y), is_valid in zip(
                            poses.coordinates[row].tolist(), poses.is_valid[row].tolist(), strict=True
                        )
                    ],
                    "keypoint_scores": poses.scores[row].tolist(),
                }
                for row in range(start, stop)
            ],
        }

    @classmethod
    def _write_presets(cls, output: TextIO) -> None:
        separator: str = cls.PRESET_SEPARATOR
        names: list[str] = [
            *(
                f"{TOP_DOWN_PRESETS.group}{separator}{method.value}{separator}{name}"
                for method in TopDownMethod
                for name in TOP_DOWN_PRESETS.names(method)
            ),
            *(
                f"{BOTTOM_UP_PRESETS.group}{separator}{method.value}{separator}{name}"
                for method in BottomUpMethod
                for name in BOTTOM_UP_PRESETS.names(method)
            ),
        ]
        output.write("\n".join(names) + "\n")
