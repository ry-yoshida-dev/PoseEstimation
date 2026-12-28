import math
from collections.abc import Callable

import numpy as np
import pytest
from color.container import Hex

from pose_estimation import Side
from pose_estimation.visualization import (
    ColorMode,
    ConfidenceOpacity,
    ConfidencePalette,
    PartScales,
    PersonLabel,
    PoseStyle,
    SidePalette,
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


def test_confidence_palette_interpolates_and_clamps() -> None:
    palette = ConfidencePalette(
        colors=(Hex(value="#000000"), Hex(value="#646464"), Hex(value="#c80000")), low_score=0.2, high_score=0.8
    )
    colors = palette.colors_of(np.asarray([[0.0, 0.2, 0.35], [0.5, 0.8, 7.0], [np.nan, 0.65, 0.5]]))
    assert colors.dtype == np.uint8
    np.testing.assert_array_equal(colors[0], [[0, 0, 0], [0, 0, 0], [50] * 3])
    np.testing.assert_array_equal(colors[1], [[100] * 3, [200, 0, 0], [200, 0, 0]])
    np.testing.assert_array_equal(colors[2], [[0, 0, 0], [150, 50, 50], [100] * 3])


@pytest.mark.parametrize(("low_score", "high_score"), [(0.5, 0.5), (0.9, 0.3), (math.nan, 0.9)])
def test_confidence_palette_rejects_invalid(low_score: float, high_score: float) -> None:
    with pytest.raises(ValueError, match="low_score"):
        ConfidencePalette(low_score=low_score, high_score=high_score)


def test_confidence_palette_needs_two_colors_and_defaults_to_viridis() -> None:
    with pytest.raises(ValueError, match="two colors"):
        ConfidencePalette(colors=(Hex(value="#000000"),))
    np.testing.assert_array_equal(
        ConfidencePalette().colors_of(np.asarray([0.0, 0.5, 1.0])), [[68, 1, 84], [33, 145, 140], [253, 231, 37]]
    )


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
        PoseStyle(outline_opacity=1.5)
    with pytest.raises(ValueError):
        PoseStyle(box_padding=-0.1)
    with pytest.raises(ValueError):
        PoseStyle(box_corner_length=0.0)
    with pytest.raises(ValueError):
        PoseStyle(image_reference_share=0.0)
    with pytest.raises(ValueError, match="face"):
        PartScales(face=0.0)
    assert PoseStyle.tracking().color_mode is ColorMode.BY_INSTANCE
    assert PoseStyle.tracking().is_box_drawn
    assert hash(PoseStyle()) == hash(PoseStyle())
