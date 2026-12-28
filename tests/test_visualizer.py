from collections.abc import Callable

import numpy as np
import pytest
from array_type import FloatArray, UInt8Array
from color.container import Hex
from geometry import Box2DFormat, Boxes2D
from image_drawing import BoxShape, Canvas, ChannelOrder, DrawingBackend, OpenCVDrawer
from PIL import Image
from synthetic_scene import SyntheticScene

from pose_estimation import (
    COCO_17,
    COCO_WHOLEBODY_133,
    BodyPart,
    CocoKeypoint,
    ImageCoordinateSpace,
    PixelOrigin,
    PoseResult,
    StandardLayout,
)
from pose_estimation.visualization import (
    ColorMode,
    PersonLabel,
    PoseStyle,
    PoseVisualizer,
    SizeRule,
)
from pose_estimation.visualization.person_geometry import PersonGeometry

BACKENDS: list[DrawingBackend] = list(DrawingBackend)


def _pixels(size: float) -> SizeRule:
    return SizeRule(ratio=0.0, minimum=size, maximum=size)


def _downsample(image: UInt8Array, factor: int) -> FloatArray:
    height, width = image.shape[0] // factor, image.shape[1] // factor
    return image.reshape(height, factor, width, factor, 3).astype(np.float64).mean(axis=(1, 3))


def _render(style: PoseStyle, width: int, height: int) -> UInt8Array:
    poses = SyntheticScene.coco_poses(width, height)
    return PoseVisualizer(style).draw(SyntheticScene.gradient(width, height), poses, channel_order=ChannelOrder.RGB)


def test_rendering_does_not_depend_on_resolution() -> None:
    low = _render(PoseStyle(), 320, 240).astype(np.float64)
    high = _downsample(_render(PoseStyle(), 1280, 960), 4)
    background = SyntheticScene.gradient(320, 240).astype(np.float64)
    is_drawn = np.abs(low - background).max(axis=-1) > 30
    assert is_drawn.mean() > 0.02
    difference = float(np.abs(low - high).mean())
    assert difference < 2.5
    # Fixed pixel sizes, the resolution-dependent alternative, differ far more.
    fixed = PoseStyle(line_width=_pixels(5.0), joint_radius=_pixels(4.0), outline_width=_pixels(1.0))
    fixed_difference = float(np.abs(_render(fixed, 320, 240) - _downsample(_render(fixed, 1280, 960), 4)).mean())
    assert fixed_difference > 2.0 * difference


def test_sizes_scale_linearly_with_the_image() -> None:
    style = PoseStyle()
    low = PersonGeometry.measure(SyntheticScene.coco_poses(320, 240), 320, 240, style)
    high = PersonGeometry.measure(SyntheticScene.coco_poses(1280, 960), 1280, 960, style)
    np.testing.assert_allclose(high.references, 4.0 * low.references)
    np.testing.assert_allclose(style.line_width.pixels(high.references), 4.0 * style.line_width.pixels(low.references))
    np.testing.assert_allclose(high.coordinates + 0.5, 4.0 * (low.coordinates + 0.5))


def test_near_and_far_persons_get_proportional_widths() -> None:
    geometry = PersonGeometry.measure(SyntheticScene.coco_poses(640, 480), 640, 480, PoseStyle())
    np.testing.assert_allclose(geometry.references[0] / geometry.references[1], 0.6 / 0.35)
    uniform = PersonGeometry.measure(
        SyntheticScene.coco_poses(640, 480),
        640,
        480,
        PoseStyle(image_reference_share=0.5),
    )
    assert uniform.references[0] == uniform.references[1] == pytest.approx(800.0 * 0.5)


def test_box_sets_the_reference_length() -> None:
    poses = SyntheticScene.coco_poses(640, 480)
    boxes = np.asarray([[0.0, 0.0, 300.0, 400.0], [np.nan] * 4])
    geometry = PersonGeometry.measure(poses, 640, 480, PoseStyle(), Boxes2D(boxes, Box2DFormat.XYXY))
    assert geometry.references[0] == pytest.approx(500.0)
    np.testing.assert_allclose(geometry.boxes[0], boxes[0] - 0.5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pil_and_array_images_render_alike(backend: DrawingBackend) -> None:
    poses = SyntheticScene.coco_poses(160, 120)
    image = SyntheticScene.gradient(160, 120)
    original = image.copy()
    visualizer = PoseVisualizer(backend=backend)
    rgb = visualizer.draw(image, poses, channel_order=ChannelOrder.RGB)
    bgr = visualizer.draw(np.ascontiguousarray(image[..., ::-1]), poses, channel_order=ChannelOrder.BGR)
    pil = visualizer.draw(Image.fromarray(image), poses)
    assert isinstance(pil, Image.Image)
    np.testing.assert_array_equal(rgb, bgr[..., ::-1])
    np.testing.assert_array_equal(rgb, np.asarray(pil))
    np.testing.assert_array_equal(image, original)
    assert not np.array_equal(rgb, image)


def test_hidden_keypoints_are_skipped_with_their_edges() -> None:
    scores = np.ones((2, COCO_17.size))
    scores[0, CocoKeypoint.LEFT_WRIST] = 0.1
    poses = SyntheticScene.coco_poses(320, 240, scores)
    image = SyntheticScene.gradient(320, 240)
    drawn = PoseVisualizer().draw(image, poses, channel_order=ChannelOrder.RGB)
    wrist = poses.coordinates[0, CocoKeypoint.LEFT_WRIST] - 0.5
    elbow = poses.coordinates[0, CocoKeypoint.LEFT_ELBOW] - 0.5
    for point in (wrist, (wrist * 3 + elbow) / 4):
        x, y = np.rint(point).astype(int)
        np.testing.assert_array_equal(drawn[y, x], image[y, x])


def test_unscored_persons_draw_nothing() -> None:
    poses = SyntheticScene.coco_poses(160, 120, np.zeros((2, COCO_17.size)))
    image = SyntheticScene.gradient(160, 120)
    np.testing.assert_array_equal(PoseVisualizer().draw(image, poses, channel_order=ChannelOrder.RGB), image)


def test_uncertain_keypoints_fade() -> None:
    style = PoseStyle(outline_opacity=0.0, is_joint_colored_by_confidence=False)
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    certain = SyntheticScene.coco_poses(160, 120)
    scores = np.ones((2, COCO_17.size))
    scores[0, CocoKeypoint.NOSE] = 0.3
    uncertain = SyntheticScene.coco_poses(160, 120, scores)
    x, y = np.rint(certain.coordinates[0, CocoKeypoint.NOSE] - 0.5).astype(int)
    full = PoseVisualizer(style).draw(image, certain, channel_order=ChannelOrder.RGB)[y, x].astype(int)
    faded = PoseVisualizer(style).draw(image, uncertain, channel_order=ChannelOrder.RGB)[y, x].astype(int)
    np.testing.assert_allclose(faded, full * style.confidence_opacity.minimum_opacity, atol=2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("score", [0.3, 0.6, 1.0, 1.06])
def test_joints_show_their_score(backend: DrawingBackend, score: float) -> None:
    style = PoseStyle()
    poses = SyntheticScene.coco_poses(640, 480, np.full((2, COCO_17.size), score))
    drawn = PoseVisualizer(style, backend).draw(
        SyntheticScene.gradient(640, 480), poses, channel_order=ChannelOrder.RGB
    )
    x, y = np.rint(poses.coordinates[0, CocoKeypoint.LEFT_WRIST] - 0.5).astype(int)
    np.testing.assert_array_equal(drawn[y, x], style.confidence_palette.colors_of(np.asarray(min(score, 1.0))))


def test_poses_are_mapped_onto_a_larger_image() -> None:
    small = SyntheticScene.coco_poses(320, 240)
    large = SyntheticScene.coco_poses(1280, 960)
    image = SyntheticScene.gradient(1280, 960)
    from_small = PoseVisualizer().draw(image, small, channel_order=ChannelOrder.RGB)
    from_large = PoseVisualizer().draw(image, large, channel_order=ChannelOrder.RGB)
    assert float(np.abs(from_small.astype(int) - from_large.astype(int)).mean()) < 0.05


def test_pixel_center_coordinates_land_on_pixel_centers() -> None:
    space = ImageCoordinateSpace(width=40, height=40, pixel_origin=PixelOrigin.PIXEL_CENTER)
    coordinates = np.full((1, COCO_17.size, 2), np.nan)
    coordinates[0, CocoKeypoint.NOSE] = (10.0, 20.0)
    poses = PoseResult.create(COCO_17, space, coordinates)
    style = PoseStyle(joint_radius=_pixels(2.0), outline_width=_pixels(1.0))
    drawn = PoseVisualizer(style).draw(np.zeros((40, 40, 3), dtype=np.uint8), poses, channel_order=ChannelOrder.RGB)
    columns = np.nonzero(drawn[20].any(axis=-1))[0]
    assert columns.min() + columns.max() == 20


@pytest.mark.parametrize("shape", list(BoxShape))
def test_boxes_and_labels(shape: BoxShape) -> None:
    poses = PoseResult.create(
        COCO_17,
        ImageCoordinateSpace(width=320, height=240),
        SyntheticScene.standing_coco(320, 240, [(0.3, 0.55, 0.6), (0.72, 0.6, 0.35)]),
        track_ids=np.asarray([7, 9], dtype=np.int64),
        person_scores=np.asarray([0.9, np.nan]),
    )
    image = SyntheticScene.gradient(320, 240)
    plain = PoseVisualizer().draw(image, poses, channel_order=ChannelOrder.RGB)
    style = PoseStyle(is_box_drawn=True, box_shape=shape, person_label=PersonLabel.TRACK_ID_AND_SCORE)
    framed = PoseVisualizer(style).draw(image, poses, channel_order=ChannelOrder.RGB)
    assert (np.abs(framed.astype(int) - plain.astype(int)).max(axis=-1) > 40).sum() > 100
    labeled = PoseVisualizer().draw(image, poses, channel_order=ChannelOrder.RGB, labels=["walker", ""])
    assert not np.array_equal(labeled, plain)
    colored = PoseVisualizer(
        PoseStyle(is_box_drawn=True, is_box_color_fixed=True, box_color=Hex(value="#ffffff"))
    ).draw(image, poses, channel_order=ChannelOrder.RGB)
    assert (colored >= 230).all(axis=-1).sum() > 10


def test_draw_on_an_open_canvas() -> None:
    canvas = Canvas.open(SyntheticScene.gradient(160, 120), channel_order=ChannelOrder.RGB, drawer=OpenCVDrawer())
    poses = SyntheticScene.coco_poses(160, 120)
    assert PoseVisualizer().draw_on(canvas, poses) is canvas
    assert not np.array_equal(canvas.render(), SyntheticScene.gradient(160, 120))


def test_empty_batch_leaves_the_image() -> None:
    image = SyntheticScene.gradient(40, 30)
    poses = PoseResult.empty(COCO_17, ImageCoordinateSpace(width=40, height=30))
    np.testing.assert_array_equal(PoseVisualizer().draw(image, poses, channel_order=ChannelOrder.RGB), image)


def test_invalid_arguments_are_rejected() -> None:
    image = SyntheticScene.gradient(40, 30)
    poses = SyntheticScene.coco_poses(40, 30)
    visualizer = PoseVisualizer()
    with pytest.raises(ValueError, match="boxes"):
        visualizer.draw(image, poses, channel_order=ChannelOrder.RGB, boxes=Boxes2D(np.zeros((1, 4)), Box2DFormat.XYXY))
    with pytest.raises(ValueError, match="labels"):
        visualizer.draw(image, poses, channel_order=ChannelOrder.RGB, labels=["a"])
    with pytest.raises(ValueError, match="channel_order"):
        visualizer.draw(image, poses)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="channel_order"):
        visualizer.draw(Image.fromarray(image), poses, channel_order=ChannelOrder.RGB)  # type: ignore[call-overload]


@pytest.mark.parametrize("standard", list(StandardLayout))
@pytest.mark.parametrize("backend", BACKENDS)
def test_every_layout_draws(standard: StandardLayout, backend: DrawingBackend) -> None:
    poses = SyntheticScene.spread_poses(standard.layout, 120, 90)
    image = SyntheticScene.gradient(120, 90)
    drawn = PoseVisualizer(PoseStyle.tracking(), backend).draw(image, poses, channel_order=ChannelOrder.RGB)
    assert not np.array_equal(drawn, image)


def test_labels_of_all_sizes_are_placed_by_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    poses = PoseResult.create(
        COCO_17,
        ImageCoordinateSpace(width=320, height=240),
        SyntheticScene.standing_coco(320, 240, [(0.3, 0.55, 0.95), (0.8, 0.6, 0.15), (0.5, 0.5, 0.3)]),
        person_scores=np.asarray([0.2, 0.9, 0.5]),
    )
    calls: list[tuple[list[float], list[int], list[list[int]]]] = []
    original: Callable[..., Canvas[UInt8Array]] = Canvas[UInt8Array].draw_box_labels

    def recording(self: Canvas[UInt8Array], *args: object, **kwargs: object) -> Canvas[UInt8Array]:
        priorities, sizes, paddings = kwargs["priorities"], kwargs["text_sizes"], kwargs["paddings"]
        assert isinstance(priorities, np.ndarray) and isinstance(sizes, np.ndarray) and isinstance(paddings, np.ndarray)
        calls.append((priorities.tolist(), sizes.tolist(), paddings.tolist()))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Canvas, "draw_box_labels", recording)
    style = PoseStyle(label_size=SizeRule(ratio=0.1, minimum=5.0, maximum=72.0))
    PoseVisualizer(style).draw(
        SyntheticScene.gradient(320, 240), poses, channel_order=ChannelOrder.RGB, labels=["large", "small", ""]
    )
    # One call for both sizes, so the higher-scored small person's label gets its position first.
    assert len(calls) == 1
    priorities, sizes, paddings = calls[0]
    assert priorities == [0.2, 0.9]
    assert sizes[0] > sizes[1]
    assert paddings == [[max(round(size * 0.4), 1), max(round(size * 0.2), 1)] for size in sizes]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_narrowed_hand_is_drawn_as_in_the_whole_skeleton(backend: DrawingBackend) -> None:
    whole = SyntheticScene.spread_poses(COCO_WHOLEBODY_133, 320, 240)
    boxes = Boxes2D(np.tile([10.0, 10.0, 300.0, 230.0], (len(whole), 1)), Box2DFormat.XYXY)
    hand = whole.select_keypoints(BodyPart.RIGHT_HAND)
    narrowed = PoseResult.create(
        COCO_WHOLEBODY_133.restricted_to([BodyPart.RIGHT_HAND]), whole.space, hand.coordinates, boxes=boxes
    )
    is_hand = np.zeros((len(whole), COCO_WHOLEBODY_133.size), dtype=np.bool_)
    is_hand[:, hand.indices] = True
    masked = PoseResult.create(COCO_WHOLEBODY_133, whole.space, whole.coordinates, is_valid=is_hand, boxes=boxes)
    image = SyntheticScene.gradient(320, 240)
    visualizer = PoseVisualizer(backend=backend)
    drawn = visualizer.draw(image, narrowed, channel_order=ChannelOrder.RGB)
    assert not np.array_equal(drawn, image)
    np.testing.assert_array_equal(drawn, visualizer.draw(image, masked, channel_order=ChannelOrder.RGB))


@pytest.mark.parametrize("backend", BACKENDS)
def test_confident_persons_are_drawn_over_uncertain_ones(backend: DrawingBackend) -> None:
    person = SyntheticScene.standing_coco(320, 240, [(0.5, 0.55, 0.6)])[0]
    space = ImageCoordinateSpace(width=320, height=240, pixel_origin=PixelOrigin.PIXEL_CORNER)
    # Both stand at the same place, the uncertain one in the later row.
    scores = np.repeat([[0.9], [0.4]], COCO_17.size, axis=1)
    both = PoseResult.create(COCO_17, space, np.stack([person, person]), scores=scores)
    confident = PoseResult.create(COCO_17, space, person[np.newaxis], scores=scores[:1])
    visualizer = PoseVisualizer(PoseStyle(color_mode=ColorMode.BY_INSTANCE), backend=backend)
    image = SyntheticScene.gradient(320, 240)
    x, y = person[[CocoKeypoint.LEFT_HIP, CocoKeypoint.LEFT_KNEE]].mean(axis=0).astype(np.int64)
    drawn = visualizer.draw(image, both, channel_order=ChannelOrder.RGB)
    alone = visualizer.draw(image, confident, channel_order=ChannelOrder.RGB)
    assert not np.array_equal(alone[y, x], image[y, x])
    np.testing.assert_array_equal(drawn[y, x], alone[y, x])
