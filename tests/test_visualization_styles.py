import math
from collections.abc import Callable

import numpy as np
import pytest
from color.container import Hex

from pose_estimation import BodyPart, Side
from pose_estimation.visualization import (
    ColorMode,
    ConfidenceOpacity,
    PartScale,
    PersonLabel,
    PoseStyle,
    ReferenceLength,
    SidePalette,
    SizeReference,
    SizeRule,
)


def test_size_rule_scales_linearly_within_bounds() -> None:
    rule = SizeRule(ratio=0.01, minimum=1.0, maximum=20.0)
    np.testing.assert_allclose(rule.pixels(np.asarray([50.0, 400.0, 1600.0, 5000.0])), [1.0, 4.0, 16.0, 20.0])
    assert math.isnan(float(rule.pixels(np.asarray([np.nan]))[0]))


@pytest.mark.parametrize(
    ("ratio", "minimum", "maximum"), [(-0.1, 0.0, 1.0), (math.inf, 0.0, 1.0), (0.1, 2.0, 1.0), (0.1, -1.0, 1.0)]
)
def test_size_rule_rejects_invalid(ratio: float, minimum: float, maximum: float) -> None:
    with pytest.raises(ValueError):
        SizeRule(ratio=ratio, minimum=minimum, maximum=maximum)


def test_confidence_opacity_hides_fades_and_quantizes() -> None:
    mapping = ConfidenceOpacity(visibility_threshold=0.3, opaque_score=0.7, minimum_opacity=0.4, levels=4)
    scores = np.asarray([0.1, 0.3, 0.45, 0.7, 0.95, np.nan])
    is_valid = np.ones(6, dtype=np.bool_)
    np.testing.assert_allclose(mapping.opacities(scores, is_valid), [0.0, 0.4, 0.6, 1.0, 1.0, 0.0])
    assert mapping.opacities(np.asarray([0.9]), np.zeros(1, dtype=np.bool_))[0] == 0.0
    flat = ConfidenceOpacity(minimum_opacity=1.0)
    assert set(flat.opacities(scores, is_valid).tolist()) == {0.0, 1.0}


def test_confidence_opacity_step_when_scores_coincide() -> None:
    mapping = ConfidenceOpacity(visibility_threshold=0.5, opaque_score=0.5)
    np.testing.assert_allclose(mapping.opacities(np.asarray([0.4, 0.5]), np.ones(2, dtype=np.bool_)), [0.0, 1.0])


@pytest.mark.parametrize(
    "build",
    [
        lambda: ConfidenceOpacity(visibility_threshold=0.8, opaque_score=0.5),
        lambda: ConfidenceOpacity(minimum_opacity=0.0),
        lambda: ConfidenceOpacity(minimum_opacity=1.5),
        lambda: ConfidenceOpacity(levels=1),
        lambda: ConfidenceOpacity(opaque_score=math.nan),
    ],
)
def test_confidence_opacity_rejects_invalid(build: Callable[[], ConfidenceOpacity]) -> None:
    with pytest.raises(ValueError):
        build()


def test_size_reference_kinds() -> None:
    diagonals = np.asarray([100.0, np.nan])
    np.testing.assert_array_equal(SizeReference().lengths(diagonals, 300, 400), diagonals)
    np.testing.assert_allclose(
        SizeReference(kind=ReferenceLength.IMAGE_DIAGONAL, image_share=0.5).lengths(diagonals, 300, 400), [250, 250]
    )
    np.testing.assert_allclose(
        SizeReference(kind=ReferenceLength.FIXED_PIXELS, fixed_pixels=80.0).lengths(diagonals, 300, 400), [80, 80]
    )
    with pytest.raises(ValueError):
        SizeReference(image_share=0.0)
    with pytest.raises(ValueError):
        SizeReference(fixed_pixels=math.inf)


def test_person_label_texts() -> None:
    assert PersonLabel.NONE.text(3, 0.9) == ""
    assert PersonLabel.TRACK_ID.text(3, 0.9) == "#3"
    assert PersonLabel.SCORE.text(3, 0.912) == "0.91"
    assert PersonLabel.TRACK_ID_AND_SCORE.text(3, 0.9) == "#3 0.90"
    assert PersonLabel.TRACK_ID_AND_SCORE.text(None, math.nan) == ""
    assert PersonLabel.SCORE.text(None, None) == ""


def test_side_palette_lookup() -> None:
    palette = SidePalette(left=Hex(value="#000001"), right=Hex(value="#000002"), center=Hex(value="#000003"))
    assert palette.color_of(Side.LEFT) == palette.left
    assert palette.color_of(Side.RIGHT) == palette.right
    assert palette.color_of(Side.CENTER) == palette.center


def test_pose_style_validation_and_presets() -> None:
    with pytest.raises(ValueError):
        PoseStyle(palette=())
    with pytest.raises(ValueError):
        PoseStyle(outline_opacity=1.5)
    with pytest.raises(ValueError):
        PoseStyle(box_padding=-0.1)
    with pytest.raises(ValueError):
        PoseStyle(box_corner_length=0.0)
    with pytest.raises(ValueError):
        PoseStyle(part_scales=(PartScale(BodyPart.HANDS, 0.5), PartScale(BodyPart.HANDS, 0.3)))
    with pytest.raises(ValueError):
        PartScale(BodyPart.FACE, 0.0)
    assert PoseStyle.tracking().color_mode is ColorMode.BY_INSTANCE
    assert PoseStyle.tracking().is_box_drawn
    assert PoseStyle.uniform().size_reference.kind is ReferenceLength.IMAGE_DIAGONAL
    assert PoseStyle.flat().outline_color is None
    assert hash(PoseStyle()) == hash(PoseStyle())
