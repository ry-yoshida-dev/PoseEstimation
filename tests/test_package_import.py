import subprocess
import sys

HEAVY_MODULES: tuple[str, ...] = ("torch", "torchvision", "transformers", "cv2", "image_drawing", "PIL")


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
