# PoseEstimation

## Overview

`pose_estimation` defines what a human pose is, independently of any model: keypoint layouts that map indices to
body parts, skeleton edges with body sides for drawing, named and nested body parts (right arm within arms within
the upper body), data-defined conversion between layouts, typed, validated 2D and 3D pose containers, and a
resolution-independent pose visualizer, plus state-of-the-art estimators that fill them: top-down ViTPose, RTMPose,
RTMW and DWPose, RTMW3D with depths, one-stage RTMO and MotionBERT 3D lifting, with the reference pre- and post-processing, batched end to
end and device-resident on request. Crops are exact with the OpenCV sampler, the default on the CPU; the PyTorch
sampler, the default on a GPU, matches `cv2.warpAffine` within one gray level. The core needs NumPy only; drawing and
estimation are optional extras.

| Layout | Enum | Keypoints | Source |
| ------ | ---- | --------- | ------ |
| `COCO_17` | `CocoKeypoint` | 17 | mmpose `coco.py` |
| `COCO_WHOLEBODY_133` | `WholeBodyKeypoint` | 133: body, feet, face, both hands | mmpose `coco_wholebody.py` |
| `HALPE_26` | `HalpeKeypoint` | 26: COCO, head, neck, hip, feet | mmpose `halpe26.py` |
| `MPII_16` | `MpiiKeypoint` | 16 | mmpose `mpii.py` |
| `HUMAN36M_17` | `Human36mKeypoint` | 17, the 3D lifter skeleton | mmpose `h36m.py` |
| `OPENPOSE_BODY_25` | `Body25Keypoint` | 25: COCO, neck, mid-hip, feet | OpenPose `02_output.md` |
| `HAND_21` | `HandKeypoint` | 21: wrist and four points per finger | mmpose `coco_wholebody_hand.py` |
| `FACE_68` | `FaceKeypoint` | 68 iBUG facial landmarks | mmpose `coco_wholebody_face.py` |

Left and right are always the subject's own, as in COCO, including the face landmarks and hands. Sides and
left-right flip pairs are derived from the keypoint names (`left_*` mirrors `right_*`), never written as separate
tables. See [keypoints/](src/pose_estimation/keypoints/README.md) for adding a layout,
[conversion/](src/pose_estimation/conversion/README.md) for the layout conversions,
[results/](src/pose_estimation/results/README.md) for the pose containers,
[coordinates/](src/pose_estimation/coordinates/README.md) for what their coordinates mean, and
[visualization/](src/pose_estimation/visualization/README.md) for drawing.

## Installation

The package and its sibling packages are published on the `ry-yoshida-dev` package index:

```bash
uv pip install pose-estimation --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

From a checkout, with the same index:

```bash
uv pip install .                   # keypoints, poses and conversion
uv pip install ".[visualization]"  # plus PoseVisualizer (Pillow and OpenCV through ImageDrawing)
uv pip install ".[estimation]"     # plus the estimators run by PyTorch (ViTPose, RTMW3D, MotionBERT)
uv pip install ".[onnx]"           # plus ONNX Runtime, which RTMPose, RTMW, DWPose and RTMO need, and ONNX export (use onnxruntime-gpu for CUDA/TensorRT)
uv pip install ".[triton]"         # plus the client of a Triton server
```

## Usage

Index arrays with a layout's enum, or select a body part:

```python
import numpy as np

from pose_estimation import COCO_17, BodyPart, CocoKeypoint, ImageCoordinateSpace, PoseResult

coordinates = np.random.default_rng(0).uniform(0.0, 400.0, (2, 17, 2))  # e.g. a detector's (N, 17, 2) output
poses = PoseResult.create(COCO_17, ImageCoordinateSpace(width=640, height=480), coordinates)
right_elbows = poses.coordinates[:, CocoKeypoint.RIGHT_ELBOW]
right_arm = poses.select_keypoints(BodyPart.RIGHT_ARM)  # coordinates (N, 3, 2), scores, validity
```

Draw poses on a PIL image or an array; line widths, joints and labels are ratios of each person's size, so the
drawing looks the same at every resolution. Edges are colored by body side and fade with the keypoint scores; joints
show their score from purple at 0 to yellow at 1 (`PoseStyle(is_joint_colored_by_confidence=False)` colors them like the
edges):

```python
from image_drawing import ChannelOrder

from pose_estimation import PoseStyle, PoseVisualizer

drawing = PoseVisualizer().draw(pil_image, poses)  # a new PIL image
tracked = PoseVisualizer(PoseStyle.tracking()).draw(bgr_frame, poses, channel_order=ChannelOrder.BGR)
```

Without the visualizer, walk the edges with any drawing function:

```python
for edge, side in zip(COCO_17.edges, COCO_17.edge_sides()):
    draw_line(poses.coordinates[0, edge.start], poses.coordinates[0, edge.end], color=COLORS[side])
```

Convert 2D COCO detections for a Human3.6M 3D lifter; keypoints COCO cannot express stay missing unless the
lifter's approximations are requested:

```python
from pose_estimation import COCO_TO_HUMAN36M

lifter_input = COCO_TO_HUMAN36M.convert(poses, is_approximation_allowed=True)
```

Describe 3D coordinates explicitly:

```python
from cartesian_axis import SoftwareCoordinateSystem
from units import LengthUnit, MetricPrefix

from pose_estimation import HUMAN36M_17, Human36mKeypoint, SpatialCoordinateSpace, SpatialReference

space = SpatialCoordinateSpace(
    reference=SpatialReference.ROOT_RELATIVE,
    coordinate_system=SoftwareCoordinateSystem.OPENCV.coordinate_system,
    length_unit=LengthUnit.M,
    length_prefix=MetricPrefix.MILLI,
    root=Human36mKeypoint.ROOT,
)
joints = np.zeros((1, 17, 3))  # e.g. a lifter's (N, 17, 3) output in millimeters
poses_3d = PoseResult.create(HUMAN36M_17, space, joints)
```

## Estimation

| Model | Kind | Layout | Runtime | Weights license | Training data terms | Mirrorable |
| ----- | ---- | ------ | ------- | --------------- | ------------------- | ---------- |
| ViTPose, ViTPose++ (`top_down/vitpose/*`) | top-down, heatmaps | COCO-17 | PyTorch (transformers); ONNX Runtime, Triton after an export | Apache-2.0 + CC BY-NC 4.0 (MAE pre-training) | COCO; AIC, MPII, AP-10K, APT-36K, COCO-WholeBody for the multi-dataset models | yes, non-commercial terms carry over |
| RTMPose Body7 (`top_down/rtmpose/*_body7_*`) | top-down, SimCC | COCO-17, Halpe-26 | ONNX Runtime, Triton | Apache-2.0 | COCO, AIC, CrowdPose, MPII, JHMDB, Halpe, PoseTrack18, ImageNet-1K; COCO-WholeBody for Halpe-26 | yes |
| RTMPose Hand5 (`top_down/rtmpose/m_hand5_256x256`) | top-down, SimCC | Hand-21 | ONNX Runtime, Triton | Apache-2.0 | COCO-WholeBody hands, OneHand10K, FreiHAND, RHD, Halpe hands; AIC, COCO and ImageNet-1K initialization | yes |
| RTMW (`top_down/rtmpose/rtmw_*`) | top-down, SimCC | COCO-WholeBody 133 | ONNX Runtime, Triton | Apache-2.0 | Cocktail14, including 300W (no commercial use) | yes |
| DWPose (`top_down/rtmpose/dwpose_*`) | top-down, SimCC | COCO-WholeBody 133 | ONNX Runtime, Triton | Apache-2.0 | COCO-WholeBody, UBody; AIC, COCO and ImageNet-1K initialization | yes |
| RTMW3D (`top_down/rtmw3d/*`) | top-down, SimCC with depths | COCO-WholeBody 133 | PyTorch; ONNX Runtime, Triton after an export | Apache-2.0 | Cocktail14, including 300W (no commercial use); Human3.6M | yes |
| RTMO (`bottom_up/rtmo/*`) | one-stage | COCO-17 | ONNX Runtime, Triton | Apache-2.0 | COCO, AIC, CrowdPose, MPII, JHMDB, Halpe, PoseTrack18 | yes |
| MotionBERT (`lifting/motionbert/*`) | 2D-to-3D lifting | Human3.6M-17 | PyTorch; ONNX Runtime, Triton after an export | Apache-2.0 | Human3.6M, AMASS (no commercial use), PoseTrack18, InstaVariety | yes |

Every checkpoint is pinned by SHA-256 in [weights/](src/pose_estimation/weights/README.md) and has a preset in
[config/](src/pose_estimation/config/README.md); its `model_downloader.ModelWeights` declares the weights license
and the training datasets whose terms join it, and the `license_kit.UsePolicy` of a `ModelDownloader` is checked
before anything is downloaded. Local weights, with their path as `weights.name`, have the `weights.license` of their
section (an SPDX identifier of `license_kit.License`, e.g. `Apache-2.0`), or are undeclared when it is `null`: a use that
needs any permission is then refused unless the policy accepts unspecified uses. Catalog weights declare their own, so
`weights.license` stays `null` for them. Not included yet: Sapiens and Sapiens2 (Goliath-308 layout, custom license),
DETRPose and RF-DETR keypoints, HRNet, YOLO-pose (AGPL-3.0), VideoPose3D and mesh recovery.

Top-down estimators take persons in two ways, each in a NumPy and a tensor form, and batch every person of every
image into chunked model calls:

```python
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D

from pose_estimation import TOP_DOWN_PRESETS, TopDownLoader

estimator = TopDownLoader.load(TOP_DOWN_PRESETS.load("top_down/rtmpose/m_body7_256x192"))
# Whole images and the person boxes of all of them, in any format; the row groups say which boxes each image has.
row_groups = RowGroups.from_counts(np.array([3, 0, 5]))
# The detection scores are optional and become the person scores.
poses = estimator.estimate_boxes(images, Boxes2D(boxes_xywh, Box2DFormat.XYWH), row_groups, box_scores)
poses.coordinates  # (8, 17, 2): one array over the persons of all images
poses[0]  # PoseResult of the first image, a view of the arrays
# Person crops cut out by the caller: crop pixels, or image pixels with a CropPlacement.
crop_poses = estimator.estimate_crops(crops, placement)
```

Row `i` of the result is always box `i`: an empty, inverted or non-finite box, or one outside its image, keeps its row
with every keypoint invalid. Whatever else is known about the persons therefore follows by plain indexing:

```python
rows = np.flatnonzero(poses.person_scores >= 0.5)
poses, embeddings = poses.select(rows), embeddings[rows]  # images without a kept person stay, empty
```

### 3D poses from one image

RTMW3D also estimates how far each keypoint lies behind the midpoint of the hips. `SpatialPoseReconstructor` turns pixels
and depths into 3D poses in meters, and `SpatialPoseVisualizer` draws them from any side:

```python
from pose_estimation import SpatialPoseReconstructor, SpatialPoseVisualizer, SpatialView

estimator = TopDownLoader.load(TOP_DOWN_PRESETS.load("top_down/rtmw3d/l_cocktail14_384x288"))
poses = estimator.estimate_boxes(images, Boxes2D(boxes, Box2DFormat.XYXY), row_groups)
estimator.has_relative_depths  # True; False for models without depths, known before estimating
poses.relative_depths  # (N, 133) in meters, positive behind the hips
bodies = SpatialPoseReconstructor().reconstruct(poses)  # around the hips of each person
scene = SpatialPoseReconstructor().reconstruct(poses, camera_matrix)  # in front of the camera
SpatialPoseVisualizer(view=SpatialView(azimuth_degrees=60.0)).draw(scene[0])  # a PIL image
```

One image does not tell how large a person is, so sizes and distances assume a stature of 1.7 m unless
`BodyProportions(stature=...)` says otherwise: a child appears farther away than it is. `root_depths` takes measured
distances instead. The depths themselves are estimates: they show which arm is in front, but single keypoints can be far
off, above all hidden ones and hands. For measurements, triangulate the keypoints of several calibrated cameras.

For videos of one tracked person, MotionBERT below uses the motion as well, for the 17 joints of Human3.6M.

### Export to ONNX Runtime and Triton

RTMPose, RTMW, DWPose and RTMO are published as ONNX models. Export a ViTPose, RTMW3D or MotionBERT checkpoint once, then run it
with `execution.runtime: onnx` and the export directory as `weights.name`; every other setting stays as it was:

```python
from dataclasses import replace
from pathlib import Path

from inference_engine import RuntimeKind
from model_downloader import WeightsSettings

from pose_estimation import TOP_DOWN_PRESETS, TopDownLoader, VitPoseExporter

settings = TOP_DOWN_PRESETS.load("top_down/vitpose/plus_base")
VitPoseExporter().export(settings, Path("exports/vitpose_plus_base"))
weights = WeightsSettings(name="exports/vitpose_plus_base")
execution = replace(settings.execution, runtime=RuntimeKind.ONNX)
estimator = TopDownLoader.load(replace(settings, weights=weights, execution=execution))
```

`OnnxExportSettings(runtime=RuntimeKind.TRITON)` of InferenceEngine as the third argument writes a Triton model
repository instead, loaded with `runtime: triton`. `Rtmw3dExporter` does the same for RTMW3D and
`MotionBertExporter` for the lifter, whose exports
`LifterLoader` loads. The use of an export is checked against the licensing of the weights it was made from.

### Body parts

Name the body parts you need in the settings of an estimator or the lifter; nobody has to know a keypoint index:

```yaml
top_down:
  layout: coco_wholebody_133
  body_parts: [face, right_hand]  # [] returns every keypoint
```

```bash
python app.py config@_global_=top_down/rtmpose/rtmw_x_l_cocktail14_384x288 'top_down.body_parts=[face,right_hand]'
pose-estimate --preset top_down/rtmpose/rtmw_x_l_cocktail14_384x288 --body-parts face right_hand \
    --boxes-directory boxes --output-directory poses images/
```

```python
poses.select_keypoints(WholeBodyKeypoint.RIGHT_HAND_WRIST)  # the enum of the whole layout, also in narrowed results
poses.select_keypoints(BodyPart.FACE)
```

The results hold the union of the named parts in the order of the layout, whatever the order in the list; the skeleton
keeps the edges between them, and the visualizer draws them as in the whole skeleton. The model still estimates every
keypoint, so the coordinates are the same and nothing gets faster; person scores and boxes are those of the whole
person. The lifter needs all 17 keypoints as its input, so set `body_parts` on the lifter to narrow its 3D output, not
on the estimator before it. An unknown name, or a part the layout lacks, is reported before any weights are
downloaded.

| Layout | Keypoints | Body parts (keypoints of each) |
| ------ | --------- | ------------------------------ |
| `coco_17` | 17 | `body` (17), `upper_body` (11), `lower_body` (6), `head` (5), `torso` (4), `arms` (6), `left_arm` (3), `right_arm` (3), `legs` (6), `left_leg` (3), `right_leg` (3) |
| `coco_wholebody_133` | 133 | `body` (133), `upper_body` (121), `lower_body` (12), `head` (73), `torso` (4), `arms` (6), `left_arm` (3), `right_arm` (3), `hands` (42), `left_hand` (21), `right_hand` (21), `legs` (6), `left_leg` (3), `right_leg` (3), `feet` (6), `left_foot` (3), `right_foot` (3), `face` (68), `jawline` (17), `right_eyebrow` (5), `left_eyebrow` (5), `nose` (9), `right_eye` (6), `left_eye` (6), `mouth` (20) |
| `halpe_26` | 26 | `body` (26), `upper_body` (13), `lower_body` (13), `head` (6), `torso` (6), `arms` (6), `left_arm` (3), `right_arm` (3), `legs` (6), `left_leg` (3), `right_leg` (3), `feet` (6), `left_foot` (3), `right_foot` (3) |
| `mpii_16` | 16 | `body` (16), `upper_body` (9), `lower_body` (7), `head` (2), `torso` (6), `arms` (6), `left_arm` (3), `right_arm` (3), `legs` (6), `left_leg` (3), `right_leg` (3) |
| `human36m_17` | 17 | `body` (17), `upper_body` (9), `lower_body` (7), `head` (2), `torso` (7), `arms` (6), `left_arm` (3), `right_arm` (3), `legs` (6), `left_leg` (3), `right_leg` (3) |
| `openpose_body_25` | 25 | `body` (25), `upper_body` (12), `lower_body` (13), `head` (5), `torso` (6), `arms` (6), `left_arm` (3), `right_arm` (3), `legs` (6), `left_leg` (3), `right_leg` (3), `feet` (6), `left_foot` (3), `right_foot` (3) |
| `hand_21` | 21 | `hand` (21), `thumb` (4), `index_finger` (4), `middle_finger` (4), `ring_finger` (4), `little_finger` (4) |
| `face_68` | 68 | `face` (68), `jawline` (17), `right_eyebrow` (5), `left_eyebrow` (5), `nose` (9), `right_eye` (6), `left_eye` (6), `mouth` (20) |

`body` is every keypoint of a layout. For `coco_wholebody_133` that is all 133, face and hands included; the body without
them is `[torso, arms, legs, feet]`.

### Tensors on the device

On a GPU, keep images, boxes and results on the device. The tensor entry points of the top-down estimators never make
the host wait for the device, except where the model runtime itself does (ONNX Runtime and Triton return their outputs
after the run); RTMO waits once, for the number of persons it keeps:

```python
frames = ImageBatch.from_tensors(frames_cuda)  # image_container: images of any sizes, one tensor
tensors = estimator.estimate_box_tensors(frames, Boxes2D(boxes_cuda, Box2DFormat.XYXY), row_groups_cuda)
tensors.coordinates  # (N, K, 2) on the device, one row per box
tensors.select(rows)  # int64 rows another step kept
tensors.to_batch()  # PoseBatch, copied to NumPy
```

`row_groups_cuda` is an `inference_engine.TensorRowGroups`, the counterpart of `RowGroups` on the device.

RTMO finds the persons itself and returns box, score and pose of each on one row, the boxes clipped to the image.
MotionBERT lifts the tracked Human3.6M poses of a video, a batch whose images are its frames:

```python
from pose_estimation import BOTTOM_UP_PRESETS, LIFTER_PRESETS, BottomUpLoader, LifterLoader, PoseBatch

people = BottomUpLoader.load(BOTTOM_UP_PRESETS.load("bottom_up/rtmo/m_body7_640x640")).estimate_images(images)
frames = PoseBatch.from_results(tracked_results)  # one PoseResult with track_ids per frame
lifted = LifterLoader.load(LIFTER_PRESETS.load("lifting/motionbert/h36m")).lift(frames)
```

Every loader takes the `ModelDownloader` that fetches, verifies and checks the weights; without one, weights are
downloaded with the default Hub settings and no use is checked:

```python
from dataclasses import replace

from hugging_face_account import HubSettings
from license_kit import IntendedUse, UseAssessment, UsePolicy
from model_downloader import ModelDownloader

# Terms of the training data of these weights do not grant commercial or other non-research use, which the load refuses.
use = IntendedUse(is_commercial=False, is_research_only=True, ...)
downloader = ModelDownloader(
    hub_settings=HubSettings(cache_directory="/data/hub", is_offline=True),
    use_policy=UsePolicy(intended_use=use),
)
estimator = TopDownLoader.load(TOP_DOWN_PRESETS.load("top_down/rtmpose/m_body7_256x192"), downloader)
UseAssessment.of(estimator.license, use)  # what the use requires, such as attribution
```

Build everything from one Hydra or YAML config, with optional `model_downloader`, `use_policy` and `visualizer`
sections, and `reconstructor` and `spatial_visualizer` for 3D poses; every estimator loads its weights with the one
downloader of the config:

```python
from pose_estimation import PoseConfig, TopDownLoader

config = PoseConfig.from_config(cfg)  # top_down / bottom_up / lifter, model_downloader, use_policy, visualizer
estimator = TopDownLoader.load(config.top_down, config.model_downloader)
visualizer = config.build_visualizer()
```

```yaml
model_downloader:
  hub_settings:
    credential: environment
    cache_directory: /data/hub
    is_offline: false
use_policy:
  intended_use: {is_commercial: true, is_research_only: false, is_used_for_ai_training: false, is_modified: false,
                 is_combined: false, is_redistributed: false, is_offered_over_network: true}
  is_unspecified_accepted: false
```

The `parameters` of a section are those of its model only, checked when the settings are made; omitted ones take their
defaults. A `top_down` section names the model as its `backend`, `vitpose`, `rtmpose` or `rtmw3d`. `execution` holds the
`RuntimeSettings` of InferenceEngine: `device`, `precision`, `batch_size` (16 when omitted), `runtime`, `onnx_runtime`,
`triton_url` and `triton_protocol`. `onnx_runtime.accelerator` chooses the hardware ONNX Runtime runs
on (`auto`, `tensorrt`, `cuda`, `coreml` or `cpu`), with the TensorRT, CUDA and Core ML options below it; the presets
write every option at its default:

```yaml
top_down:
  backend: rtmpose
  parameters:
    simcc_split_ratio: 2.0
    simcc_score_rule: minimum
    input_alignment: standard
  weights:
    name: rtmpose-m-body7-256x192
    license: null  # Of local weights only, e.g. Apache-2.0
    revision: null
    is_pickle_allowed: false
  layout: coco_17
  body_parts: []  # Every keypoint, or names such as [right_arm, head]
  # input size, cropping, pixels, is_flip_test, ...
  execution:
    batch_size: 64
    runtime: onnx
    onnx_runtime:
      accelerator: auto
      tensorrt: {is_fp16_enabled: false, ...}
```

With `pkg://pose_estimation` on Hydra's search path and `config@_global_` in the defaults list
([config/](src/pose_estimation/config/README.md)), any field is overridden from the command line:

```bash
python app.py config@_global_=top_down/rtmpose/m_body7_256x192 \
    top_down.parameters.simcc_score_rule=mean top_down.execution.onnx_runtime.accelerator=tensorrt \
    top_down.execution.onnx_runtime.tensorrt.is_fp16_enabled=true
pose-estimate --preset top_down/rtmpose/m_body7_256x192 --boxes-directory boxes --output-directory poses images/
```
