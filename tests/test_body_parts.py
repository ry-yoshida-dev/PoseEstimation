import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import FloatArray, IndexArray, UInt8Array
from dictconfig_handler import DictConfigHandler
from geometry import Box2DFormat, Boxes2D
from image_container import ImageBatch
from image_tools import SamplingLibrary
from inference_engine import (
    Device,
    Precision,
    RuntimeSettings,
    TensorRowGroups,
    TorchDevicePlacement,
    TorchModelRuntime,
)
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from test_bottom_up_estimator import BrightestPixelRtmo

from pose_estimation import (
    COCO_17,
    COCO_TO_HUMAN36M,
    COCO_WHOLEBODY_133,
    BodyPart,
    CocoKeypoint,
    ImageCoordinateSpace,
    KeypointLayout,
    PoseBatch,
    PoseResult,
    RtmPoseParameters,
    SelectedKeypoints,
    Side,
    StandardLayout,
    TopDownBackend,
    WholeBodyKeypoint,
)
from pose_estimation.models.bottom_up import BottomUpSettings, RtmoPoseEstimator
from pose_estimation.models.lifting import LifterSettings, MotionBertLifter, MotionBertParameters
from pose_estimation.models.top_down import CropSettings, TopDownPoseEstimator, TopDownSettings
from pose_estimation.models.top_down.backends.rtmpose.keypoint_decoder import RtmPoseKeypointDecoder
from pose_estimation.presets import BOTTOM_UP_PRESETS, LIFTER_PRESETS, TOP_DOWN_PRESETS
from pose_estimation.results.tensors import PoseTensors

type ImagePoses = PoseBatch[ImageCoordinateSpace]

_ROOT: Path = Path(__file__).parents[1]
_CONFIG: Path = _ROOT / "src" / "pose_estimation" / "config"
_WIDTH: int = 48
_HEIGHT: int = 64
_FACE: list[int] = list(range(23, 91))
_LEFT_HAND: list[int] = list(range(91, 112))
_RIGHT_HAND: list[int] = list(range(112, 133))
_WHOLE_BODY_CASES: list[tuple[tuple[str, ...], list[int]]] = [
    (("face",), _FACE),
    (("face", "right_hand"), _FACE + _RIGHT_HAND),
    (("body", "hands"), list(range(133))),
    (("torso", "arms", "hands"), [*range(5, 13), *_LEFT_HAND, *_RIGHT_HAND]),
]


class DistinctSimcc(torch.nn.Module):
    """
    Stand-in for an RTMW model: every keypoint of every crop peaks at a bin and a score of its own.
    """

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        size: int = COCO_WHOLEBODY_133.size
        brightness: torch.Tensor = input.mean(dim=(1, 2, 3))[:, None, None]
        keypoints: torch.Tensor = torch.arange(size, dtype=torch.float32, device=input.device)[None, :, None]
        outputs: list[torch.Tensor] = []
        for bins, factor in ((_WIDTH * 2, 0.37), (_HEIGHT * 2, 0.61)):
            positions: torch.Tensor = torch.arange(bins, dtype=torch.float32, device=input.device)[None, None]
            outputs.append(torch.sin(positions * 0.05 + keypoints * factor + brightness) - 1.5 * torch.cos(keypoints))
        return outputs[0], outputs[1]


def _devices() -> list[Device]:
    return [
        Device.CPU,
        *([Device.CUDA] if torch.cuda.is_available() else []),
        *([Device.MPS] if torch.backends.mps.is_available() else []),
    ]


def _restricted(layout: KeypointLayout, *names: str) -> KeypointLayout:
    return layout.restricted_to(BodyPart.from_names(names))


def _top_down(body_parts: tuple[str, ...], device: Device, is_flip_test: bool) -> TopDownPoseEstimator:
    settings: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        weights=WeightsSettings(name="stand-in"),
        layout=StandardLayout.COCO_WHOLEBODY_133,
        body_parts=body_parts,
        input_width=_WIDTH,
        input_height=_HEIGHT,
        cropping=CropSettings(sampler=SamplingLibrary.TORCH),
        is_flip_test=is_flip_test,
        execution=RuntimeSettings(batch_size=64),
    )
    placement: TorchDevicePlacement = TorchDevicePlacement(device, Precision.FLOAT32)
    return TopDownPoseEstimator(
        settings=settings,
        model=TorchModelRuntime(DistinctSimcc(), placement, ("input",), ("simcc_x", "simcc_y")),
        decoder=RtmPoseKeypointDecoder(_WIDTH, _HEIGHT, RtmPoseParameters()),
        license=UNDECLARED_LICENSE,
    )


def _loaded(path: str) -> DictConfig:
    loaded: object = OmegaConf.load(_CONFIG / f"{path}.yaml")
    assert isinstance(loaded, DictConfig)
    return loaded


def _assert_narrowed(whole: ImagePoses, narrowed: ImagePoses, indices: list[int]) -> None:
    np.testing.assert_array_equal(narrowed.coordinates, whole.coordinates[:, indices])
    np.testing.assert_array_equal(narrowed.scores, whole.scores[:, indices])
    np.testing.assert_array_equal(narrowed.is_valid, whole.is_valid[:, indices])
    np.testing.assert_array_equal(narrowed.row_groups.offsets, whole.row_groups.offsets)
    assert whole.person_scores is not None and narrowed.person_scores is not None
    np.testing.assert_array_equal(narrowed.person_scores, whole.person_scores)


@pytest.mark.parametrize(("names", "indices"), _WHOLE_BODY_CASES, ids=lambda value: "+".join(map(str, value))[:30])
def test_restricted_layouts_hold_the_union_in_layout_order(names: tuple[str, ...], indices: list[int]) -> None:
    layout: KeypointLayout = _restricted(COCO_WHOLEBODY_133, *names)
    assert layout.names == tuple(COCO_WHOLEBODY_133.names[index] for index in indices)
    assert layout.size == len(indices)
    assert layout.full is COCO_WHOLEBODY_133
    for name in names:
        part: BodyPart = BodyPart(name)
        kept: IndexArray = layout.indices_of(part)
        assert [layout.names[index] for index in kept] == [
            COCO_WHOLEBODY_133.names[index] for index in COCO_WHOLEBODY_133.indices_of(part)
        ]


def test_the_same_keypoints_give_the_same_layout() -> None:
    layout: KeypointLayout = _restricted(COCO_WHOLEBODY_133, "face", "right_hand")
    assert _restricted(COCO_WHOLEBODY_133, "right_hand", "face") is layout
    assert _restricted(COCO_WHOLEBODY_133, "right_hand", "mouth", "face", "face") is layout
    assert _restricted(_restricted(COCO_WHOLEBODY_133, "hands", "face"), "face", "right_hand") is layout
    assert _restricted(COCO_WHOLEBODY_133) is COCO_WHOLEBODY_133
    assert _restricted(COCO_WHOLEBODY_133, "body") is COCO_WHOLEBODY_133
    assert _restricted(COCO_WHOLEBODY_133, "face") is not layout


def test_restricted_layouts_keep_edges_with_both_ends_and_whole_parts() -> None:
    layout: KeypointLayout = _restricted(COCO_WHOLEBODY_133, "arms", "right_hand")
    whole_edges: list[list[int]] = COCO_WHOLEBODY_133.edge_indices.tolist()
    kept_edges: list[list[int]] = layout.edge_indices.tolist()
    named: set[frozenset[str]] = {frozenset(COCO_WHOLEBODY_133.names[index] for index in edge) for edge in whole_edges}
    kept: set[frozenset[str]] = {frozenset(layout.names[index] for index in edge) for edge in kept_edges}
    assert kept == {edge for edge in named if edge <= set(layout.names)}
    assert layout.supports(BodyPart.RIGHT_ARM)
    assert not layout.supports(BodyPart.HANDS)
    assert set(layout.sides) == {Side.LEFT, Side.RIGHT}
    # The left hand's mirror images are gone, so no permutation mirrors the layout, but the arms still pair up.
    with pytest.raises(ValueError, match="mirror images"):
        _ = layout.flip_permutation
    assert len(layout.flip_pairs) == 3
    both: KeypointLayout = _restricted(COCO_WHOLEBODY_133, "hands")
    np.testing.assert_array_equal(both.flip_permutation, [*range(21, 42), *range(21)])


def test_members_of_the_whole_layout_select_in_narrowed_poses() -> None:
    layout: KeypointLayout = _restricted(COCO_17, "right_arm", "head")
    coordinates: FloatArray = np.random.default_rng(0).uniform(0.0, 9.0, (2, COCO_17.size, 2))
    space: ImageCoordinateSpace = ImageCoordinateSpace(width=10, height=10)
    kept: IndexArray = COCO_17.indices_of(list(layout.keypoints))
    poses: PoseResult[ImageCoordinateSpace] = PoseResult.create(layout, space, coordinates[:, kept])
    np.testing.assert_array_equal(
        poses.select_keypoints(CocoKeypoint.RIGHT_WRIST).coordinates[:, 0], coordinates[:, CocoKeypoint.RIGHT_WRIST]
    )
    np.testing.assert_array_equal(poses.select_keypoints(BodyPart.RIGHT_ARM).coordinates, coordinates[:, [6, 8, 10]])
    with pytest.raises(KeyError, match="left_wrist"):
        poses.select_keypoints(CocoKeypoint.LEFT_WRIST)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("is_flip_test", [False, True])
@pytest.mark.parametrize(("names", "indices"), _WHOLE_BODY_CASES, ids=lambda value: "+".join(map(str, value))[:30])
def test_top_down_results_are_the_parts_of_the_whole_result(
    names: tuple[str, ...], indices: list[int], is_flip_test: bool, device: Device
) -> None:
    pixels: UInt8Array = np.random.default_rng(0).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    images: list[Image.Image] = [Image.fromarray(pixels)]
    corners: FloatArray = np.asarray([[5.0, 5.0, 45.0, 70.0], [40.0, 10.0, 90.0, 75.0]])
    boxes: Boxes2D[FloatArray] = Boxes2D(corners, Box2DFormat.XYXY)
    scores: FloatArray = np.asarray([0.9, 0.4])
    whole: TopDownPoseEstimator = _top_down((), device, is_flip_test)
    narrowed: TopDownPoseEstimator = _top_down(names, device, is_flip_test)
    full: ImagePoses = whole.estimate_boxes(images, boxes, box_scores=scores)
    assert full.is_valid.any() and not full.is_valid.all()
    poses: ImagePoses = narrowed.estimate_boxes(images, boxes, box_scores=scores)
    assert poses.layout is narrowed.layout is _restricted(COCO_WHOLEBODY_133, *names)
    _assert_narrowed(full, poses, indices)
    assert poses[0].select_keypoints(BodyPart(names[0])).scores.shape[0] == 2
    frames: torch.Tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(narrowed.device)
    tensors: PoseTensors = narrowed.estimate_box_tensors(
        ImageBatch.from_tensor(frames),
        Boxes2D(torch.from_numpy(corners).float().to(narrowed.device), Box2DFormat.XYXY),
        TensorRowGroups(torch.tensor([0, 2], device=narrowed.device), 2),
        torch.from_numpy(scores).float().to(narrowed.device),
    )
    assert tensors.layout is narrowed.layout
    assert tuple(tensors.coordinates.shape) == (2, len(indices), 2)
    np.testing.assert_allclose(tensors.to_batch().coordinates, poses.coordinates, atol=1e-3)


@pytest.mark.parametrize("device", _devices())
def test_bottom_up_results_are_the_parts_of_the_whole_result(device: Device) -> None:
    def build(body_parts: tuple[str, ...]) -> RtmoPoseEstimator:
        return RtmoPoseEstimator(
            settings=BottomUpSettings(
                weights=WeightsSettings(name="stand-in"), body_parts=body_parts, input_width=160, input_height=160
            ),
            model=TorchModelRuntime(
                _SpreadRtmo(), TorchDevicePlacement(device, Precision.FLOAT32), ("input",), ("dets", "keypoints")
            ),
            license=UNDECLARED_LICENSE,
        )

    pixels: UInt8Array = np.random.default_rng(1).integers(0, 256, (120, 200, 3), dtype=np.uint8)
    images: list[Image.Image] = [Image.fromarray(pixels)]
    whole: ImagePoses = build(()).estimate_images(images)
    narrowed: ImagePoses = build(("right_leg", "left_arm")).estimate_images(images)
    assert len(whole) == 1
    assert len(np.unique(whole.coordinates[0], axis=0)) == COCO_17.size
    _assert_narrowed(whole, narrowed, [5, 7, 9, 12, 14, 16])


class _SpreadRtmo(BrightestPixelRtmo):
    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        detections, keypoints = super().forward(input)
        steps: torch.Tensor = torch.arange(COCO_17.size, dtype=input.dtype, device=input.device)
        return detections, keypoints + steps[None, None, :, None] * 0.05


class _DistinctLifter(torch.nn.Module):
    def forward(self, motion: torch.Tensor) -> torch.Tensor:
        return motion * 1.5 + torch.arange(17.0, device=motion.device)[None, None, :, None] * 0.01


def _lifter(*body_parts: str) -> MotionBertLifter:
    return MotionBertLifter(
        settings=LifterSettings(
            weights=WeightsSettings(name="stand-in"),
            body_parts=body_parts,
            parameters=MotionBertParameters(clip_length=4),
        ),
        model=TorchModelRuntime(
            _DistinctLifter(), TorchDevicePlacement(Device.CPU, Precision.FLOAT32), ("motion",), ("pose3d",)
        ),
        license=UNDECLARED_LICENSE,
    )


def test_the_lifter_takes_every_keypoint_and_returns_the_parts() -> None:
    space: ImageCoordinateSpace = ImageCoordinateSpace(width=200, height=100)
    coordinates: FloatArray = np.random.default_rng(2).uniform(10.0, 90.0, (6, 1, 17, 2))
    frames: ImagePoses = COCO_TO_HUMAN36M.convert(
        PoseBatch.from_results(
            [
                PoseResult.create(COCO_17, space, frame, track_ids=np.asarray([4], dtype=np.int64))
                for frame in coordinates
            ]
        ),
        is_approximation_allowed=True,
    )
    full: KeypointLayout = StandardLayout.HUMAN36M_17.layout
    layout: KeypointLayout = _restricted(full, "legs")
    whole = _lifter().lift(frames)
    narrowed = _lifter("legs").lift(frames)
    assert narrowed.layout is layout
    np.testing.assert_array_equal(narrowed.coordinates, whole.select_keypoints(BodyPart.LEGS).coordinates)
    np.testing.assert_array_equal(narrowed.scores, whole.select_keypoints(BodyPart.LEGS).scores)
    legs: SelectedKeypoints = frames.select_keypoints(BodyPart.LEGS)
    input_legs: ImagePoses = replace(
        frames, layout=layout, coordinates=legs.coordinates, scores=legs.scores, is_valid=legs.is_valid
    )
    with pytest.raises(ValueError, match="lifting needs every keypoint"):
        _lifter("legs").lift(input_legs)


def test_an_override_names_the_parts_of_every_estimator() -> None:
    for path, key, expected in (
        ("top_down/rtmpose/rtmw_x_l_cocktail14_384x288", "top_down", _FACE + _RIGHT_HAND),
        ("top_down/rtmpose/dwpose_l_ucoco_384x288", "top_down", _FACE + _RIGHT_HAND),
    ):
        overridden: object = OmegaConf.merge(
            _loaded(path), OmegaConf.from_dotlist([f"{key}.body_parts=[face,right_hand]"])
        )
        assert isinstance(overridden, DictConfig)
        settings: TopDownSettings = DictConfigHandler(cfg=overridden).build_dataclass(TopDownSettings, key=key)
        assert settings.body_parts == ("face", "right_hand")
        assert settings.output_layout.names == tuple(COCO_WHOLEBODY_133.names[index] for index in expected)
    bottom_up: DictConfig = _loaded("bottom_up/rtmo/s_body7_640x640")
    bottom_up.bottom_up.body_parts = ["head"]
    assert DictConfigHandler(cfg=bottom_up).build_dataclass(BottomUpSettings, key="bottom_up").output_layout.size == 5
    lifter: DictConfig = _loaded("lifting/motionbert/h36m")
    lifter.lifter.body_parts = ["right_arm"]
    assert DictConfigHandler(cfg=lifter).build_dataclass(LifterSettings, key="lifter").output_layout.size == 3


def test_presets_write_body_parts_and_keep_every_keypoint() -> None:
    settings: list[TopDownSettings | BottomUpSettings | LifterSettings] = [
        *(TOP_DOWN_PRESETS.load(name) for name in TOP_DOWN_PRESETS.names()),
        *(BOTTOM_UP_PRESETS.load(name) for name in BOTTOM_UP_PRESETS.names()),
        *(LIFTER_PRESETS.load(name) for name in LIFTER_PRESETS.names()),
    ]
    assert all(entry.output_layout.restriction is None for entry in settings)
    for path in _CONFIG.rglob("*.yaml"):
        assert path.read_text(encoding="utf-8").count("\n  body_parts: []\n") == 1, path


def test_wrong_parts_are_reported_when_the_settings_are_made() -> None:
    path: str = "top_down/rtmpose/m_body7_256x192"
    for value, message in (
        ("tail", "unknown body parts.*valid names: body, upper_body"),
        ("right_wrist", "unknown body parts"),
        ("face", "'coco_17' has no body parts.*supported: body"),
    ):
        config: DictConfig = _loaded(path)
        config.top_down.body_parts = [value]
        with pytest.raises(ValueError, match=message):
            DictConfigHandler(cfg=config).build_dataclass(TopDownSettings, key="top_down")
    for invalid in ("face", None):
        config = _loaded(path)
        config.top_down.body_parts = invalid
        with pytest.raises(TypeError):
            DictConfigHandler(cfg=config).build_dataclass(TopDownSettings, key="top_down")


def test_the_readme_gives_the_size_of_every_part_of_every_layout() -> None:
    text: str = (_ROOT / "README.md").read_text(encoding="utf-8")
    rows: dict[str, list[tuple[str, int]]] = {
        str(layout): [(str(part), int(count)) for part, count in re.findall(r"`([a-z_]+)` \((\d+)\)", str(parts))]
        for layout, parts in re.findall(r"^\| `([a-z0-9_]+)` \| \d+ \| (.*) \|$", text, re.MULTILINE)
    }
    assert rows == {
        standard.value: [(part.value, len(standard.layout.indices_of(part))) for part in standard.layout.parts]
        for standard in StandardLayout
    }


def test_member_values_index_the_whole_layout_only() -> None:
    layout: KeypointLayout = _restricted(COCO_WHOLEBODY_133, "right_hand")
    assert int(WholeBodyKeypoint.RIGHT_HAND_WRIST) == 112
    assert layout.index_of(WholeBodyKeypoint.RIGHT_HAND_WRIST) == 0
