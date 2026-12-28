import subprocess
import sys

import pytest

HEAVY_MODULES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "transformers",
    "onnxruntime",
    "cv2",
    "PIL",
    "image_drawing",
    "inference_engine",
    "model_downloader",
    "model_loader",
    "data_scaler",
    "sklearn",
    "omegaconf",
    "dictconfig_handler",
)


def test_package_import_loads_no_heavy_module() -> None:
    script: str = (
        "import sys\n"
        + "import pose_estimation\n"
        + f"print(','.join(name for name in {HEAVY_MODULES!r} if name in sys.modules))\n"
    )
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert completed.stdout.strip() == ""


def test_visualization_names_load_on_first_access() -> None:
    import pose_estimation
    from pose_estimation.visualization import PoseVisualizer

    assert pose_estimation.PoseVisualizer is PoseVisualizer
    assert "PoseStyle" in pose_estimation.__all__


def test_estimation_names_load_on_first_access() -> None:
    import pose_estimation
    from pose_estimation.configuration import PoseConfig
    from pose_estimation.models.top_down import TopDownPoseEstimator
    from pose_estimation.presets import TOP_DOWN_PRESETS

    assert pose_estimation.PoseConfig is PoseConfig
    assert pose_estimation.TOP_DOWN_PRESETS is TOP_DOWN_PRESETS
    assert pose_estimation.TopDownPoseEstimator is TopDownPoseEstimator


def test_unknown_names_raise_attribute_errors() -> None:
    import pose_estimation

    with pytest.raises(AttributeError):
        _ = pose_estimation.NotAName
