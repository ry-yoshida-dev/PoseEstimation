import io
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from model_downloader import ModelDownloader
from PIL import Image
from test_bottom_up_estimator import make_estimator as bottom_up_estimator
from test_rtmw3d import make_estimator as depth_estimator
from test_top_down_estimator import make_estimator as top_down_estimator

from pose_estimation import COCO_17
from pose_estimation.cli import EstimateCommand
from pose_estimation.models.bottom_up import BottomUpLoader, BottomUpSettings, RtmoPoseEstimator
from pose_estimation.models.top_down import TopDownLoader, TopDownPoseEstimator, TopDownSettings

_DOWNLOADERS: list[ModelDownloader | None] = []


def _top_down(_: TopDownSettings, model_downloader: ModelDownloader | None = None) -> TopDownPoseEstimator:
    _DOWNLOADERS.append(model_downloader)
    return top_down_estimator()


def _bottom_up(_: BottomUpSettings, model_downloader: ModelDownloader | None = None) -> RtmoPoseEstimator:
    _DOWNLOADERS.append(model_downloader)
    return bottom_up_estimator()


def _read(path: Path) -> dict[str, object]:
    document: object = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return cast(dict[str, object], document)


def _persons(document: dict[str, object]) -> list[dict[str, object]]:
    persons: object = document["persons"]
    assert isinstance(persons, list)
    return cast(list[dict[str, object]], persons)


def _scene(directory: Path) -> Path:
    images: Path = directory / "images"
    images.mkdir()
    pixels: np.ndarray = np.zeros((240, 320, 3), dtype=np.uint8)
    pixels[70, 40] = 255
    Image.fromarray(pixels).save(images / "street.png")
    (images / "notes.txt").write_text("not an image", encoding="utf-8")
    boxes: Path = directory / "boxes"
    boxes.mkdir()
    document: dict[str, object] = {
        "box_format": "xywh",
        "detections": [
            {"class_name": "person", "confidence": 0.9, "box": [10.0, 20.0, 96.0, 128.0]},
            {"class_name": "car", "confidence": 0.95, "box": [0.0, 0.0, 50.0, 50.0]},
            {"class_name": "person", "confidence": 0.1, "box": [0.0, 0.0, 50.0, 50.0]},
        ],
    }
    (boxes / "street.json").write_text(json.dumps(document), encoding="utf-8")
    return images


def test_presets_are_listed() -> None:
    output: io.StringIO = io.StringIO()
    EstimateCommand.run(["--list-presets"], output, io.StringIO())
    names: list[str] = output.getvalue().split()
    assert "top_down/rtmpose/m_body7_256x192" in names
    assert "bottom_up/rtmo/s_body7_640x640" in names
    assert "top_down/vitpose/base_simple" in names
    assert not any(name.startswith("lifting/") for name in names)


def test_top_down_estimation_writes_poses_and_drawings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _top_down)
    images: Path = _scene(tmp_path)
    output: io.StringIO = io.StringIO()
    EstimateCommand.run(
        [
            str(images),
            "--preset",
            "top_down/rtmpose/m_body7_256x192",
            "--boxes-directory",
            str(tmp_path / "boxes"),
            "--min-box-score",
            "0.5",
            "--output-directory",
            str(tmp_path / "poses"),
            "--drawing-directory",
            str(tmp_path / "drawings"),
        ],
        output,
        io.StringIO(),
    )
    document: dict[str, object] = _read(tmp_path / "poses" / "street.json")
    assert document["box_format"] == "xyxy"
    assert document["layout"] == COCO_17.name
    assert document["keypoint_names"] == list(COCO_17.names)
    persons: list[dict[str, object]] = _persons(document)
    assert len(persons) == 1
    person: dict[str, object] = persons[0]
    assert person["box"] == [10.0, 20.0, 106.0, 148.0]
    assert person["score"] == 0.9
    keypoints: FloatArray = np.asarray(person["keypoints"], dtype=np.float64)
    np.testing.assert_allclose(keypoints, np.tile([40.0, 70.0], (17, 1)), atol=0.5)
    assert (tmp_path / "drawings" / "street.png").is_file()
    assert output.getvalue() == f"{images / 'street.png'}: 1 persons\n"


def test_every_image_gets_the_boxes_of_its_own_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _top_down)
    images: Path = _scene(tmp_path)
    corners: dict[str, float] = {"avenue": 1.0, "park": 2.0, "street": 3.0}
    for name, corner in corners.items():
        Image.new("RGB", (320, 240)).save(images / f"{name}.png")
        # The lowest confidence kept is the option's value itself.
        detections: list[dict[str, object]] = [
            {"class_name": "person", "confidence": confidence, "box": [corner, corner, 90.0, 90.0]}
            for confidence in (0.5, 0.49)
        ]
        document: dict[str, object] = {"box_format": "xyxy", "detections": detections}
        (tmp_path / "boxes" / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    arguments: list[str] = [str(images), "--preset", "top_down/rtmpose/m_body7_256x192", "--images-per-batch", "2"]
    arguments += ["--boxes-directory", str(tmp_path / "boxes"), "--min-box-score", "0.5"]
    EstimateCommand.run([*arguments, "--output-directory", str(tmp_path / "poses")], io.StringIO(), io.StringIO())
    for name, corner in corners.items():
        persons: list[dict[str, object]] = _persons(_read(tmp_path / "poses" / f"{name}.json"))
        assert [person["box"] for person in persons] == [[corner, corner, 90.0, 90.0]]


def test_unreadable_files_are_reported_and_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(BottomUpLoader, "load", _bottom_up)
    images: Path = _scene(tmp_path)
    (images / "broken.jpg").write_bytes(b"no image")
    # A 16-bit depth map: its gray levels cannot be brought down to 8 bits without knowing their range.
    Image.fromarray(np.full((40, 40), 1000, dtype=np.uint16)).save(images / "depth.png")
    Image.open(images / "street.png").save(images / "avenue.png")
    output, warnings = io.StringIO(), io.StringIO()
    arguments: list[str] = [str(images), "--preset", "bottom_up/rtmo/s_body7_640x640", "--images-per-batch", "2"]
    EstimateCommand.run([*arguments, "--output-directory", str(tmp_path / "out")], output, warnings)
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["avenue.json", "street.json"]
    assert output.getvalue() == f"{images / 'avenue.png'}: 1 persons\n{images / 'street.png'}: 1 persons\n"
    lines: list[str] = warnings.getvalue().splitlines()
    assert lines[0].startswith(f"skipping {images / 'broken.jpg'}: ")
    assert lines[1].startswith(f"skipping {images / 'depth.png'}: ")
    assert lines[2] == "skipped 2 of 4 image files."


def test_body_parts_narrow_the_written_keypoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def load(settings: TopDownSettings, model_downloader: ModelDownloader | None = None) -> TopDownPoseEstimator:
        return top_down_estimator(body_parts=settings.body_parts)

    monkeypatch.setattr(TopDownLoader, "load", load)
    images: Path = _scene(tmp_path)
    arguments: list[str] = [str(images), "--preset", "top_down/rtmpose/m_body7_256x192"]
    arguments += ["--boxes-directory", str(tmp_path / "boxes"), "--output-directory", str(tmp_path / "poses")]
    arguments += ["--drawing-directory", str(tmp_path / "drawings"), "--body-parts", "right_arm", "head"]
    EstimateCommand.run(arguments, io.StringIO(), io.StringIO())
    document: dict[str, object] = _read(tmp_path / "poses" / "street.json")
    names: list[str] = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]
    names += ["right_shoulder", "right_elbow", "right_wrist"]
    assert document["keypoint_names"] == names
    keypoints: FloatArray = np.asarray(_persons(document)[0]["keypoints"], dtype=np.float64)
    assert keypoints.shape == (len(names), 2)
    assert (tmp_path / "drawings" / "street.png").is_file()


def test_bottom_up_estimation_needs_no_boxes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(BottomUpLoader, "load", _bottom_up)
    images: Path = _scene(tmp_path)
    EstimateCommand.run(
        [
            str(images / "street.png"),
            "--preset",
            "bottom_up/rtmo/s_body7_640x640",
            "--output-directory",
            str(tmp_path / "out"),
            "--offline",
            "--hub-cache-directory",
            str(tmp_path / "hub"),
        ],
        io.StringIO(),
        io.StringIO(),
    )
    assert len(_persons(_read(tmp_path / "out" / "street.json"))) == 1
    # The options reach the one downloader every estimator loads its weights with.
    downloader: ModelDownloader | None = _DOWNLOADERS[-1]
    assert downloader is not None
    assert downloader.hub_settings.is_offline
    assert downloader.hub_settings.cache_directory == str(tmp_path / "hub")


def test_config_files_choose_the_estimator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(BottomUpLoader, "load", _bottom_up)
    images: Path = _scene(tmp_path)
    config: Path = tmp_path / "pose.yaml"
    config.write_text(
        "bottom_up:\n  weights: {name: rtmo-s-body7-640x640}\n  execution: {runtime: onnx}\n"
        + "visualizer:\n  style:\n    is_box_drawn: true\n",
        encoding="utf-8",
    )
    EstimateCommand.run(
        [
            str(images),
            "--config",
            str(config),
            "--output-directory",
            str(tmp_path / "out"),
            "--drawing-directory",
            str(tmp_path / "drawn"),
        ],
        io.StringIO(),
        io.StringIO(),
    )
    assert (tmp_path / "drawn" / "street.png").is_file()


@pytest.mark.parametrize(
    "arguments",
    [
        ["image.png", "--output-directory", "out"],
        ["image.png", "--preset", "top_down/rtmpose/m_body7_256x192", "--output-directory", "out"],
        ["image.png", "--preset", "lifting/motionbert/h36m", "--output-directory", "out"],
        ["image.png", "--preset", "bottom_up/rtmo/s_body7_640x640", "--flip-test", "--output-directory", "out"],
        ["image.png", "--preset", "bottom_up/rtmo/s_body7_640x640"],
        [
            "image.png",
            "--preset",
            "bottom_up/rtmo/s_body7_640x640",
            "--output-directory",
            "out",
            "--body-parts",
            "face",
        ],
        [
            "image.png",
            "--preset",
            "bottom_up/rtmo/s_body7_640x640",
            "--output-directory",
            "out",
            "--body-parts",
            "tail",
        ],
        [
            "image.png",
            "--preset",
            "bottom_up/rtmo/s_body7_640x640",
            "--images-per-batch",
            "0",
            "--output-directory",
            "out",
        ],
    ],
)
def test_invalid_arguments_exit_before_loading(tmp_path: Path, arguments: list[str]) -> None:
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(tmp_path / "image.png")
    located: list[str] = [
        str(tmp_path / argument) if argument in {"image.png", "out"} else argument for argument in arguments
    ]
    with pytest.raises(SystemExit):
        EstimateCommand.run(located, io.StringIO(), io.StringIO())


def test_images_without_a_box_file_are_reported_and_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _top_down)
    images: Path = _scene(tmp_path)
    Image.open(images / "street.png").save(images / "avenue.png")
    output, warnings = io.StringIO(), io.StringIO()
    arguments: list[str] = [str(images), "--preset", "top_down/rtmpose/m_body7_256x192"]
    arguments += ["--boxes-directory", str(tmp_path / "boxes"), "--output-directory", str(tmp_path / "poses")]
    EstimateCommand.run(arguments, output, warnings)
    assert [path.name for path in (tmp_path / "poses").iterdir()] == ["street.json"]
    lines: list[str] = warnings.getvalue().splitlines()
    assert lines[0].startswith(f"skipping {images / 'avenue.png'}: no avenue.json")
    assert lines[1] == "skipped 1 of 2 image files."


@pytest.mark.parametrize(
    ("detection", "message"),
    [
        ('{"box": [1, 2, 3], "confidence": 0.5}', "four numbers"),
        ('{"box": [1, 2, 3, null], "confidence": 0.5}', "four numbers"),
        ('{"box": [1, 2, 3, 4], "confidence": "0.5"}', "must be a number"),
        ('{"box": [1, 2, 3, 4], "confidence": Infinity}', "finite"),
        ('{"box": [1, 2, 3, 4], "confidence": NaN}', "finite"),
        (f'{{"box": [1, 2, 3, 1{"0" * 400}]}}', "too large"),
        ("[" * 100_000, "unusable box file"),  # A RecursionError up to Python 3.13, then invalid JSON.
        ("{", "unusable box file"),
    ],
)
def test_unusable_box_files_exit_before_loading(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], detection: str, message: str
) -> None:
    images: Path = _scene(tmp_path)
    (tmp_path / "boxes" / "street.json").write_text(f'{{"detections": [{detection}]}}', encoding="utf-8")
    arguments: list[str] = [str(images), "--preset", "top_down/rtmpose/m_body7_256x192"]
    arguments += ["--boxes-directory", str(tmp_path / "boxes"), "--output-directory", str(tmp_path / "poses")]
    with pytest.raises(SystemExit):
        EstimateCommand.run(arguments, io.StringIO(), io.StringIO())
    assert message in capsys.readouterr().err


def test_options_of_the_other_estimator_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    images: Path = _scene(tmp_path)
    boxes: list[str] = ["--boxes-directory", str(tmp_path / "boxes"), "--output-directory", str(tmp_path / "poses")]
    with pytest.raises(SystemExit):
        EstimateCommand.run(
            [str(images), "--preset", "bottom_up/rtmo/s_body7_640x640", *boxes], io.StringIO(), io.StringIO()
        )
    assert "top-down estimators only" in capsys.readouterr().err
    config: Path = tmp_path / "pose.yaml"
    config.write_text(
        "bottom_up:\n  weights: {name: rtmo-s-body7-640x640}\n  execution: {runtime: onnx}\n"
        + "top_down:\n  backend: rtmpose\n  weights: {name: rtmpose-m-body7-256x192}\n  layout: coco_17\n"
        + "  input_width: 192\n  input_height: 256\n  execution: {runtime: onnx}\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        EstimateCommand.run([str(images), "--config", str(config), *boxes], io.StringIO(), io.StringIO())
    assert "keep the one to run" in capsys.readouterr().err


_TOP_DOWN: tuple[str, ...] = ("--preset", "top_down/rtmpose/m_body7_256x192")


def _refuse_loading(_: TopDownSettings, model_downloader: ModelDownloader | None = None) -> TopDownPoseEstimator:
    raise AssertionError("the model must not be loaded")


def _spelled(directory: Path, spelling: str) -> Path:
    match spelling:
        case "same":
            return directory
        case "relative":
            return Path(os.path.relpath(directory))
        case "symlink":
            link: Path = directory.parent / f"link_{directory.name}"
            link.symlink_to(directory, target_is_directory=True)
            return link
        case _:
            other_case: Path = directory.with_name(directory.name.upper())
            if not other_case.exists():
                pytest.skip("the file system tells upper from lower case")
            return other_case


@pytest.mark.parametrize("spelling", ["same", "relative", "symlink", "case"])
@pytest.mark.parametrize("option", ["--output-directory", "--drawing-directory"])
def test_inputs_are_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str, spelling: str
) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _refuse_loading)
    images: Path = _scene(tmp_path)
    boxes: Path = tmp_path / "boxes"
    is_output: bool = option == "--output-directory"
    kept: Path = boxes / "street.json" if is_output else images / "street.png"
    before: bytes = kept.read_bytes()
    directory: Path = _spelled(kept.parent, spelling)
    outputs: list[str] = [option, str(directory)]
    if not is_output:
        outputs += ["--output-directory", str(tmp_path / "poses")]
    with pytest.raises(SystemExit):
        EstimateCommand.run(
            [str(images), *_TOP_DOWN, "--boxes-directory", str(boxes), *outputs], io.StringIO(), io.StringIO()
        )
    assert f"would overwrite the {'box file' if is_output else 'image'}" in capsys.readouterr().err
    assert kept.read_bytes() == before


def test_poses_may_be_written_next_to_the_images_and_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _top_down)
    images: Path = _scene(tmp_path)
    arguments: list[str] = [str(images), *_TOP_DOWN, "--boxes-directory", str(tmp_path / "boxes")]
    arguments += ["--output-directory", str(images), "--drawing-directory", str(tmp_path / "drawings")]
    for _ in range(2):
        EstimateCommand.run(arguments, io.StringIO(), io.StringIO())
    assert len(_persons(_read(images / "street.json"))) == 2


@pytest.mark.parametrize(
    ("options", "message"),
    [(["--min-box-score", "nan"], "must be a number"), (["--drawing-directory", "FILE"], "is not a directory")],
)
def test_unusable_options_exit_before_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    message: str,
) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _refuse_loading)
    images: Path = _scene(tmp_path)
    arguments: list[str] = [str(images), *_TOP_DOWN, "--boxes-directory", str(tmp_path / "boxes")]
    arguments += ["--output-directory", str(tmp_path / "poses")]
    arguments += [str(images / "notes.txt") if option == "FILE" else option for option in options]
    with pytest.raises(SystemExit):
        EstimateCommand.run(arguments, io.StringIO(), io.StringIO())
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("is_broken", [False, True])
def test_weights_that_cannot_be_loaded_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], is_broken: bool
) -> None:
    images: Path = _scene(tmp_path)
    weights: Path = tmp_path / "model.onnx"
    if is_broken:
        weights.write_bytes(b"not a model")
    config: Path = tmp_path / "pose.yaml"
    config.write_text(
        f"bottom_up:\n  weights: {{name: {weights}}}\n  execution: {{runtime: onnx, device: cpu}}\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        EstimateCommand.run(
            [str(images), "--config", str(config), "--output-directory", str(tmp_path / "poses")],
            io.StringIO(),
            io.StringIO(),
        )
    message: str = capsys.readouterr().err
    assert "the model cannot be loaded" in message and "model.onnx" in message
    assert not (tmp_path / "poses").exists()


def _bottom_up_arguments(images: Sequence[Path], output: Path) -> list[str]:
    paths: list[str] = [str(image) for image in images]
    return [*paths, "--preset", "bottom_up/rtmo/s_body7_640x640", "--output-directory", str(output)]


@pytest.mark.parametrize("names", [("A", "a"), ("\u00e9", "e\u0301")], ids=["case", "accent"])
def test_images_never_share_one_output_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], names: tuple[str, str]
) -> None:
    monkeypatch.setattr(BottomUpLoader, "load", _bottom_up)
    images: list[Path] = [tmp_path / str(index) / f"{name}.png" for index, name in enumerate(names)]
    for image in images:
        image.parent.mkdir()
        Image.new("RGB", (32, 32)).save(image)
    output: Path = tmp_path / "poses"
    with pytest.raises(SystemExit):
        EstimateCommand.run(_bottom_up_arguments(images, output), io.StringIO(), io.StringIO())
    assert "overwrite each other" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "obstacle", ["below a file", "read-only directory", "directory", "read-only file", "long name"]
)
def test_outputs_that_cannot_be_written_are_reported_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], obstacle: str
) -> None:
    def refuse_loading(_: BottomUpSettings, model_downloader: ModelDownloader | None = None) -> RtmoPoseEstimator:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(BottomUpLoader, "load", refuse_loading)
    if os.geteuid() == 0 and obstacle.startswith("read-only"):
        pytest.skip("root writes everywhere")
    image: Path = tmp_path / f"{'n' * 251 if obstacle == 'long name' else 'street'}.png"
    Image.new("RGB", (32, 32)).save(image)
    output: Path = tmp_path / "poses"
    output.mkdir()
    match obstacle:
        case "below a file":
            output = image / "poses"
        case "read-only directory":
            output.chmod(0o500)
        case "directory":
            (output / "street.json").mkdir()
        case "read-only file":
            (output / "street.json").touch(mode=0o400)
        case _:
            pass
    with pytest.raises(SystemExit):
        EstimateCommand.run(_bottom_up_arguments([image], output), io.StringIO(), io.StringIO())
    message: str = capsys.readouterr().err
    assert "is not a directory" in message or "cannot be written to" in message or "cannot be overwritten" in message
    assert "the model" not in message


def test_a_failing_write_ends_the_run_with_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(BottomUpLoader, "load", _bottom_up)
    images: Path = _scene(tmp_path)
    output: Path = tmp_path / "poses"
    output.mkdir()
    (output / "street.json").symlink_to(tmp_path / "unmounted" / "street.json")
    with pytest.raises(SystemExit) as error:
        EstimateCommand.run(_bottom_up_arguments([images], output), io.StringIO(), io.StringIO())
    assert error.value.code == 1
    assert "cannot write the files of" in capsys.readouterr().err


def test_a_config_that_is_not_yaml_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    images: Path = _scene(tmp_path)
    config: Path = tmp_path / "pose.yaml"
    config.write_text("bottom_up: [", encoding="utf-8")
    with pytest.raises(SystemExit):
        EstimateCommand.run(
            [str(images), "--config", str(config), "--output-directory", str(tmp_path / "poses")],
            io.StringIO(),
            io.StringIO(),
        )
    assert "pose.yaml" in capsys.readouterr().err


def _with_depths(_: TopDownSettings, model_downloader: ModelDownloader | None = None) -> TopDownPoseEstimator:
    return depth_estimator()


def _spatial_arguments(directory: Path, images: Path) -> list[str]:
    arguments: list[str] = [str(images), "--boxes-directory", str(directory / "boxes")]
    arguments += ["--output-directory", str(directory / "poses")]
    return [*arguments, "--spatial-drawing-directory", str(directory / "spatial")]


def test_depths_are_written_and_drawn_in_3d(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _with_depths)
    images: Path = _scene(tmp_path)
    arguments: list[str] = [*_spatial_arguments(tmp_path, images), "--preset", "top_down/rtmw3d/l_cocktail14_384x288"]
    EstimateCommand.run([*arguments, "--drawing-directory", str(tmp_path / "drawings")], io.StringIO(), io.StringIO())
    for person in _persons(_read(tmp_path / "poses" / "street.json")):
        depths: object = person["relative_depths"]
        assert isinstance(depths, list)
        assert len(cast(list[float], depths)) == COCO_17.size
    assert Image.open(tmp_path / "spatial" / "street.png").size == (800, 800)
    assert Image.open(tmp_path / "drawings" / "street.png").size == (320, 240)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--preset", "top_down/rtmpose/m_body7_256x192"], "estimates depths"),
        (["--preset", "top_down/rtmw3d/l_cocktail14_384x288", "--body-parts", "face"], "follows from its limbs"),
        (["--preset", "top_down/rtmw3d/l_cocktail14_384x288", "--drawing-directory", "SPATIAL"], "must differ"),
    ],
    ids=["no depths", "no limbs", "one directory"],
)
def test_3d_drawings_that_cannot_be_made_are_refused_before_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    message: str,
) -> None:
    monkeypatch.setattr(TopDownLoader, "load", _refuse_loading)
    arguments: list[str] = _spatial_arguments(tmp_path, _scene(tmp_path))
    arguments += [str(tmp_path / "spatial") if option == "SPATIAL" else option for option in options]
    with pytest.raises(SystemExit):
        EstimateCommand.run(arguments, io.StringIO(), io.StringIO())
    assert message in capsys.readouterr().err
