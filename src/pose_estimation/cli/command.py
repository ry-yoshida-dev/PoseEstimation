import argparse
import itertools
import json
import math
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TextIO

import numpy as np
from array_type import FloatArray
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D
from hugging_face_account import HubSettings
from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    HighBitDepth,
    ImageExtension,
    ImageFormat,
    ImageIterator,
)
from inference_engine import Device, Precision, RuntimeSettings
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from ..configuration import PoseConfig
from ..coordinates import ImageCoordinateSpace, SpatialCoordinateSpace
from ..models.bottom_up import BottomUpLoader, BottomUpSettings, RtmoPoseEstimator
from ..models.top_down import TopDownLoader, TopDownPoseEstimator, TopDownSettings
from ..presets import BOTTOM_UP_PRESETS, TOP_DOWN_PRESETS
from ..results import PoseBatch, PoseResult
from .box_file_reader import BoxFileReader

if TYPE_CHECKING:
    from ..visualization import PoseVisualizer, SpatialPoseVisualizer


class EstimateCommand:
    """
    The ``pose-estimate`` command: estimates the 2D poses of persons in image files and directories.

    The estimator comes from a packaged preset (``--preset top_down/rtmpose/m_body7_256x192`` or ``--preset
    bottom_up/rtmo/m_body7_640x640``) or from a YAML file holding a ``top_down`` or ``bottom_up`` section and optionally
    ``model_downloader``, ``use_policy``, ``visualizer``, ``reconstructor`` and ``spatial_visualizer`` sections
    (``--config``, read by ``PoseConfig.from_config``); the other options override it. A top-down estimator needs person
    boxes: ``--boxes-directory`` holds one ``<stem>.json`` per image in the format ``object-detect`` writes, with its
    ``box_format``; images without a box file are reported and skipped. A bottom-up estimator finds the persons itself.
    Images are estimated ``--images-per-batch`` at a time, all their persons in one batched call. Each image gets
    ``<stem>.json`` in the output directory with the layout, the keypoint names (those of ``--body-parts`` when given)
    and every person's XYXY box, score and keypoints in image pixels (pixel-center origin; null where a keypoint is not
    found), and, with ``--drawing-directory``, ``<stem>.png`` with the drawn poses. A model that estimates depths,
    RTMW3D, adds the ``relative_depths`` of the keypoints in meters behind the hips, and ``--spatial-drawing-directory``
    gets ``<stem>.png`` with the 3D poses reconstructed from them, side by side. Invalid arguments and box files, and
    directories that cannot be written to, or in which a written file would replace an image, a box file or the file of
    another image, are reported before any model is loaded.

    Installed as the ``pose-estimate`` script.
    """

    DIRECTORY_EXTENSIONS: ClassVar[tuple[ImageExtension, ...]] = (
        ImageExtension.JPG,
        ImageExtension.JPEG,
        ImageExtension.PNG,
        ImageExtension.BMP,
        ImageExtension.WEBP,
        ImageExtension.GIF,
        ImageExtension.TIFF,
    )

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
            If the arguments are invalid, e.g. a missing path, an unknown preset or invalid settings, a written file
            would replace an image, a box file or the file of another image, a file cannot be written, or the model
            cannot be loaded.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.is_listing_presets:
            cls._write_presets(output)
            return
        if not namespace.images or namespace.output_directory is None:
            parser.error("images and --output-directory are required.")
        if namespace.images_per_batch < 1:
            parser.error("--images-per-batch must be at least 1.")
        if math.isnan(namespace.min_box_score):
            parser.error("--min-box-score must be a number. got nan")
        try:
            image_paths: list[str] = ImageIterator.find_paths(
                namespace.images, is_recursive=namespace.is_recursive, extensions=cls.DIRECTORY_EXTENSIONS
            )
            ImageIterator.check_distinct_stems(image_paths)
        except (OSError, ValueError) as error:
            parser.error(cls._message(error))
        try:
            config: PoseConfig = cls._config(parser, namespace)
        except Exception as error:  # noqa: BLE001 - YAML, OmegaConf and the settings fail with unrelated types.
            parser.error(cls._message(error))
        if config.top_down is not None and config.bottom_up is not None:
            parser.error("the configuration has a top_down and a bottom_up section; keep the one to run.")
        image_count: int = len(image_paths)
        person_boxes: dict[str, tuple[Boxes2D[FloatArray], FloatArray]] = {}
        if config.top_down is not None:
            person_boxes = cls._person_boxes(parser, namespace, image_paths)
            for image_path in image_paths:
                stem: str = Path(image_path).stem
                if stem not in person_boxes:
                    warnings.write(f"skipping {image_path}: no {stem}.json in {namespace.boxes_directory}\n")
            image_paths = [image_path for image_path in image_paths if Path(image_path).stem in person_boxes]
        elif namespace.boxes_directory is not None:
            parser.error("--boxes-directory applies to top-down estimators only.")
        output_directory: Path = namespace.output_directory
        drawing_directory: Path | None = namespace.drawing_directory
        spatial_directory: Path | None = namespace.spatial_drawing_directory
        visualizer: PoseVisualizer | None = None
        spatial_visualizer: SpatialPoseVisualizer | None = None
        try:
            if spatial_directory is not None:
                cls._check_reconstructable(config)
            cls._check_outputs(
                image_paths, namespace.boxes_directory, output_directory, drawing_directory, spatial_directory
            )
            if drawing_directory is not None:
                visualizer = cls._visualizer(config)
            if spatial_directory is not None:
                spatial_visualizer = cls._spatial_visualizer(config)
        except (ImportError, OSError, ValueError) as error:
            parser.error(cls._message(error))
        estimator: TopDownPoseEstimator | RtmoPoseEstimator
        try:
            if config.top_down is not None:
                estimator = TopDownLoader.load(config.top_down, config.model_downloader)
            elif config.bottom_up is not None:
                estimator = BottomUpLoader.load(config.bottom_up, config.model_downloader)
            else:
                parser.error("the configuration has no top_down or bottom_up section.")
        except Exception as error:  # noqa: BLE001 - downloads, licenses, runtimes and devices fail with unrelated types.
            parser.error(f"the model cannot be loaded: {cls._message(error)}")
        try:
            for directory in (output_directory, drawing_directory, spatial_directory):
                if directory is not None:
                    directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parser.error(cls._message(error))
        # One unusable file must not stop a run over a whole directory: it is reported and skipped.
        files: ImageIterator = ImageIterator(
            ImageFormat.ARRAY,
            image_paths,
            high_bit_depth=HighBitDepth.RAISE,
            is_unreadable_skipped=True,
            warnings=warnings,
        )
        for loaded in itertools.batched(files, namespace.images_per_batch):
            paths: list[Path] = [Path(files.pending_paths.popleft()) for _ in loaded]
            images: list[ArrayImageContainer] = [
                ArrayImageContainer.from_input(image, channel_order=ChannelOrder.RGB) for image in loaded
            ]
            poses: PoseBatch[ImageCoordinateSpace] = cls._estimate(
                estimator, images, [person_boxes[path.stem] for path in paths] if person_boxes else []
            )
            spatial_poses: PoseBatch[SpatialCoordinateSpace] | None = (
                None if spatial_visualizer is None else config.reconstructor.reconstruct(poses)
            )
            for index, (path, image, result) in enumerate(zip(paths, images, poses, strict=True)):
                text: str = json.dumps(cls._document(path, result), indent=2, ensure_ascii=False)
                drawing: Image.Image | None = (
                    None if visualizer is None else visualizer.draw(Image.fromarray(image.value), result)
                )
                spatial_drawing: Image.Image | None = (
                    None
                    if spatial_visualizer is None or spatial_poses is None
                    else spatial_visualizer.draw(spatial_poses[index])
                )
                try:
                    (output_directory / f"{path.stem}.json").write_text(text + "\n", encoding="utf-8")
                    if drawing is not None and drawing_directory is not None:
                        drawing.save(drawing_directory / f"{path.stem}.png")
                    if spatial_drawing is not None and spatial_directory is not None:
                        spatial_drawing.save(spatial_directory / f"{path.stem}.png")
                except OSError as error:
                    # A full disk or a lost volume fails for the images after this one too.
                    parser.exit(1, f"{parser.prog}: error: cannot write the files of {path}: {cls._message(error)}\n")
            counts: list[int] = poses.row_groups.counts.tolist()
            output.write("".join(f"{path}: {count} persons\n" for path, count in zip(paths, counts, strict=True)))
            output.flush()
        skipped_count: int = image_count - len(image_paths) + len(files.skipped)
        if skipped_count:
            warnings.write(f"skipped {skipped_count} of {image_count} image files.\n")

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="pose-estimate", description="Estimate 2D human poses in images with a top-down or bottom-up model."
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument("--output-directory", type=Path, help="directory receiving <stem>.json")
        parser.add_argument("--drawing-directory", type=Path, help="directory receiving <stem>.png with drawn poses")
        parser.add_argument(
            "--spatial-drawing-directory",
            type=Path,
            help="directory receiving <stem>.png with the 3D poses of a model that estimates depths (rtmw3d)",
        )
        parser.add_argument("--recursive", dest="is_recursive", action="store_true", help="search sub-directories too")
        parser.add_argument(
            "--preset", help="packaged preset as group/backend/name, e.g. top_down/rtmpose/m_body7_256x192"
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
        parser.add_argument("--batch-size", type=int, help="most crops or images per model call")
        parser.add_argument(
            "--flip-test", dest="is_flip_test", action=argparse.BooleanOptionalAction, help="average mirrored crops"
        )
        parser.add_argument("--device", type=Device, choices=list(Device))
        parser.add_argument("--precision", type=Precision, choices=list(Precision))
        parser.add_argument("--hub-cache-directory", type=Path, help="Hugging Face cache; omitted uses HF_HUB_CACHE")
        parser.add_argument(
            "--offline", dest="is_offline", action="store_true", help="load weights from the caches only"
        )
        parser.add_argument(
            "--list-presets", dest="is_listing_presets", action="store_true", help="print the packaged presets and exit"
        )
        return parser

    @classmethod
    def _config(cls, parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> PoseConfig:
        if (namespace.preset is None) == (namespace.config is None):
            parser.error("exactly one of --preset or --config is required.")
        config: PoseConfig
        if namespace.preset is not None:
            name: str = namespace.preset
            if name in TOP_DOWN_PRESETS.names():
                config = PoseConfig(top_down=TOP_DOWN_PRESETS.load(name))
            elif name in BOTTOM_UP_PRESETS.names():
                config = PoseConfig(bottom_up=BOTTOM_UP_PRESETS.load(name))
            else:
                raise KeyError(f"{name} is not a preset of a 2D estimator; see --list-presets.")
        else:
            if not namespace.config.is_file():
                raise FileNotFoundError(f"no config file at {namespace.config}")
            loaded: object = OmegaConf.load(namespace.config)
            if not isinstance(loaded, DictConfig):
                raise TypeError(f"{namespace.config} must hold a mapping.")
            config = PoseConfig.from_config(loaded)
        hub: HubSettings = config.model_downloader.hub_settings
        model_downloader: ModelDownloader = replace(
            config.model_downloader,
            hub_settings=replace(
                hub,
                cache_directory=hub.cache_directory
                if namespace.hub_cache_directory is None
                else str(namespace.hub_cache_directory),
                is_offline=hub.is_offline or bool(namespace.is_offline),
            ),
        )
        config = replace(config, model_downloader=model_downloader)
        if config.top_down is not None:
            return replace(config, top_down=cls._top_down(config.top_down, namespace))
        if config.bottom_up is not None:
            return replace(config, bottom_up=cls._bottom_up(config.bottom_up, namespace))
        return config

    @classmethod
    def _top_down(cls, settings: TopDownSettings, namespace: argparse.Namespace) -> TopDownSettings:
        return replace(
            settings,
            body_parts=settings.body_parts if namespace.body_parts is None else tuple(namespace.body_parts),
            is_flip_test=settings.is_flip_test if namespace.is_flip_test is None else bool(namespace.is_flip_test),
            execution=cls._execution(settings.execution, namespace),
        )

    @classmethod
    def _bottom_up(cls, settings: BottomUpSettings, namespace: argparse.Namespace) -> BottomUpSettings:
        if namespace.is_flip_test is not None:
            raise ValueError("--flip-test applies to top-down estimators only.")
        return replace(
            settings,
            body_parts=settings.body_parts if namespace.body_parts is None else tuple(namespace.body_parts),
            execution=cls._execution(settings.execution, namespace),
        )

    @staticmethod
    def _execution(execution: RuntimeSettings, namespace: argparse.Namespace) -> RuntimeSettings:
        return replace(
            execution,
            batch_size=execution.batch_size if namespace.batch_size is None else namespace.batch_size,
            device=execution.device if namespace.device is None else namespace.device,
            precision=execution.precision if namespace.precision is None else namespace.precision,
        )

    @staticmethod
    def _message(error: Exception) -> str:
        # str() of a KeyError is the repr of its message.
        return str(error.args[0] if isinstance(error, KeyError) and error.args else error) or repr(error)

    @staticmethod
    def _check_outputs(
        image_paths: Sequence[str],
        boxes_directory: Path | None,
        output_directory: Path,
        drawing_directory: Path | None,
        spatial_directory: Path | None,
    ) -> None:
        """
        Refuse directories that cannot take the files, or in which one would replace an image or a box file.
        """
        stems: list[str] = [Path(image_path).stem for image_path in image_paths]
        longest_stem: str = max(stems, key=lambda stem: len(os.fsencode(stem)))
        if None not in (drawing_directory, spatial_directory) and os.path.realpath(
            str(drawing_directory)
        ) == os.path.realpath(str(spatial_directory)):
            raise ValueError("--drawing-directory and --spatial-drawing-directory must differ; both get <stem>.png.")
        targets: list[tuple[str, Path, str]] = [
            (option, directory, suffix)
            for option, directory, suffix in (
                ("--output-directory", output_directory, ".json"),
                ("--drawing-directory", drawing_directory, ".png"),
                ("--spatial-drawing-directory", spatial_directory, ".png"),
            )
            if directory is not None
        ]
        for option, directory, suffix in targets:
            existing: Path = next(path for path in (directory, *directory.absolute().parents) if path.exists())
            if not existing.is_dir():
                raise NotADirectoryError(f"{option} {directory}: {existing} is not a directory.")
            try:
                with tempfile.TemporaryDirectory(dir=existing) as trial_directory:
                    (Path(trial_directory) / f"{longest_stem}{suffix}").touch()
            except OSError as error:
                raise OSError(
                    f"{option} {directory} cannot be written to: {error.strerror}: {error.filename}"
                ) from error
        inputs: list[tuple[str, Path]] = [("image", Path(image_path)) for image_path in image_paths]
        if boxes_directory is not None:
            inputs += [("box file", boxes_directory / f"{stem}.json") for stem in stems]
        # Comparing the files, not their names, covers links, relative paths and file systems that ignore case.
        kinds: dict[tuple[int, int], str] = {}
        for kind, path in inputs:
            status: os.stat_result = path.stat()
            kinds[status.st_dev, status.st_ino] = kind
        written: list[tuple[str, Path]] = [
            (option, directory / f"{stem}{suffix}") for option, directory, suffix in targets for stem in stems
        ]
        for option, path in written:
            if not path.exists():
                continue
            status = path.stat()
            replaced: str | None = kinds.get((status.st_dev, status.st_ino))
            if replaced is not None:
                raise ValueError(f"{path} would overwrite the {replaced}; choose another {option}.")
            if not path.is_file() or not os.access(path, os.W_OK):
                raise PermissionError(f"{path} exists and cannot be overwritten; choose another {option}.")

    @staticmethod
    def _visualizer(config: PoseConfig) -> "PoseVisualizer":
        if config.visualizer is not None:
            return config.build_visualizer()
        from ..visualization import PoseStyle, PoseVisualizer

        return PoseVisualizer(PoseStyle(is_box_drawn=True))

    @staticmethod
    def _spatial_visualizer(config: PoseConfig) -> "SpatialPoseVisualizer":
        if config.spatial_visualizer is not None:
            return config.spatial_visualizer
        from ..visualization import SpatialPoseVisualizer

        return SpatialPoseVisualizer()

    @staticmethod
    def _check_reconstructable(config: PoseConfig) -> None:
        if config.top_down is None or not config.top_down.backend.is_depth_estimated:
            raise ValueError("--spatial-drawing-directory needs a model that estimates depths, such as rtmw3d.")
        # Refuses body parts without the limbs, which tell the size of a person.
        config.reconstructor.body.segments(config.top_down.output_layout)

    @staticmethod
    def _person_boxes(
        parser: argparse.ArgumentParser, namespace: argparse.Namespace, image_paths: Sequence[str]
    ) -> dict[str, tuple[Boxes2D[FloatArray], FloatArray]]:
        """
        Boxes and scores of the persons of each image that has a box file, by the stem of the image.
        """
        directory: Path | None = namespace.boxes_directory
        if directory is None:
            parser.error("a top-down estimator needs --boxes-directory.")
        paths: list[Path] = [directory / f"{Path(image).stem}.json" for image in image_paths]
        present: list[Path] = [path for path in paths if path.is_file()]
        if not present:
            parser.error(f"--boxes-directory {directory} has no <stem>.json of any image.")
        person_boxes: dict[str, tuple[Boxes2D[FloatArray], FloatArray]] = {}
        for path in present:
            try:
                person_boxes[path.stem] = BoxFileReader.read(path, namespace.box_classes, namespace.min_box_score)
            except (OSError, TypeError, ValueError, OverflowError, RecursionError) as error:
                parser.error(f"unusable box file {path}: {error}")
        return person_boxes

    @staticmethod
    def _estimate(
        estimator: TopDownPoseEstimator | RtmoPoseEstimator,
        images: Sequence[ArrayImageContainer],
        person_boxes: Sequence[tuple[Boxes2D[FloatArray], FloatArray]],
    ) -> PoseBatch[ImageCoordinateSpace]:
        if not isinstance(estimator, TopDownPoseEstimator):
            return estimator.estimate_images(images)
        # Every image's boxes are converted to XYXY and packed, so all persons of the mini-batch share one call.
        return estimator.estimate_boxes(
            images,
            Boxes2D.concatenate([boxes.with_format(Box2DFormat.XYXY) for boxes, _ in person_boxes]),
            RowGroups.from_counts(np.array([len(boxes) for boxes, _ in person_boxes], dtype=np.int64)),
            box_scores=np.concatenate([scores for _, scores in person_boxes]),
        )

    @staticmethod
    def _document(path: Path, poses: PoseResult[ImageCoordinateSpace]) -> dict[str, object]:
        boxes: FloatArray | None = None if poses.boxes is None else poses.boxes.to_format(Box2DFormat.XYXY)
        person_scores: FloatArray | None = poses.person_scores
        depths: FloatArray | None = poses.relative_depths

        def number(value: float) -> float | None:
            return value if math.isfinite(value) else None

        return {
            "image": str(path),
            "width": poses.space.width,
            "height": poses.space.height,
            "layout": poses.layout.name,
            "keypoint_names": list(poses.layout.names),
            "box_format": Box2DFormat.XYXY.value,
            "pixel_origin": poses.space.pixel_origin.value,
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
                    **({} if depths is None else {"relative_depths": [number(z) for z in depths[row].tolist()]}),
                }
                for row in range(len(poses))
            ],
        }

    @staticmethod
    def _write_presets(output: TextIO) -> None:
        output.write("\n".join([*TOP_DOWN_PRESETS.names(), *BOTTOM_UP_PRESETS.names()]) + "\n")
