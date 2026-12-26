# PoseEstimation

## Overview

`pose_estimation` defines what a human pose is, independently of any model: keypoint layouts that map indices to
body parts, skeleton edges with body sides for drawing, named and nested body parts (right arm within arms within
the upper body), data-defined conversion between layouts, typed, validated 2D and 3D pose containers, and a
resolution-independent pose visualizer, plus state-of-the-art estimators that fill them: top-down ViTPose, RTMPose,
RTMW and DWPose, one-stage RTMO and MotionBERT 3D lifting, with the reference pre- and post-processing (exact with
the OpenCV sampler; the default PyTorch sampler matches `cv2.warpAffine` within one gray level), batched end to
end and device-resident on request. The core needs NumPy only; drawing and estimation are optional extras.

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
[conversion/](src/pose_estimation/conversion/README.md) for the layout conversions, and
[poses/](src/pose_estimation/poses/README.md) for the containers and coordinate spaces, and
[visualization/](src/pose_estimation/visualization/README.md) for drawing.

## Installation

The package and its sibling packages are published on the `ry-yoshida-dev` package index:

```bash
pip install pose-estimation --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

From a checkout, with the same index:

```bash
pip install .                   # keypoints, poses and conversion
pip install ".[visualization]"  # plus PoseVisualizer (Pillow and OpenCV through ImageDrawing)
pip install ".[estimation]"     # plus the estimators run by PyTorch (ViTPose, MotionBERT)
pip install ".[onnx]"           # plus ONNX Runtime for RTMPose, RTMW, DWPose and RTMO (use onnxruntime-gpu for CUDA/TensorRT)
```

## Usage

Index arrays type-safely with a layout's enum, or select body parts by name:

```python
import numpy as np

from pose_estimation import COCO_17, BodyPart, CocoKeypoint, ImageCoordinateSpace, PoseBatch

coordinates = np.random.default_rng(0).uniform(0.0, 400.0, (2, 17, 2))  # e.g. a detector's (N, 17, 2) output
poses = PoseBatch.create(COCO_17, ImageCoordinateSpace(width=640, height=480), coordinates)
right_elbows = poses.coordinates[:, CocoKeypoint.RIGHT_ELBOW]
right_arm = poses.select(BodyPart.RIGHT_ARM)  # coordinates (N, 3, 2), scores, validity
```

Draw poses on a PIL image or an array; line widths, joints and labels are ratios of each person's size, so the
drawing looks the same at every resolution. Edges are colored by body side over a dark outline and fade with the
keypoint scores:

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

lifter_input = COCO_TO_HUMAN36M.apply(poses, is_approximation_allowed=True)
```

Describe 3D coordinates explicitly:

```python
from cartesian_axis import SoftwareCoordinateSystem
from units import LengthUnit, MetricPrefix

from pose_estimation import HUMAN36M_17, SpatialCoordinateSpace, SpatialReference

space = SpatialCoordinateSpace(
    reference=SpatialReference.ROOT_RELATIVE,
    coordinate_system=SoftwareCoordinateSystem.OPENCV.coordinate_system,
    length_unit=LengthUnit.M,
    length_prefix=MetricPrefix.MILLI,
    root_name="root",
)
joints = np.zeros((1, 17, 3))  # e.g. a lifter's (N, 17, 3) output in millimeters
poses_3d = PoseBatch.create(HUMAN36M_17, space, joints)
```

## Estimation

| Model | Kind | Layout | Runtime | Weights license | Training data terms | Mirrorable |
| ----- | ---- | ------ | ------- | --------------- | ------------------- | ---------- |
| ViTPose, ViTPose++ (`top_down/vitpose/*`) | top-down, heatmaps | COCO-17 | PyTorch (transformers) | Apache-2.0 + CC BY-NC 4.0 (MAE pre-training) | COCO; AIC, MPII, AP-10K, APT-36K, COCO-WholeBody for the multi-dataset models | yes, non-commercial terms carry over |
| RTMPose Body7 (`top_down/rtmpose/*_body7_*`) | top-down, SimCC | COCO-17, Halpe-26 | ONNX Runtime, Triton | Apache-2.0 | COCO, AIC, CrowdPose, MPII, JHMDB, Halpe, PoseTrack18, ImageNet-1K; COCO-WholeBody for Halpe-26 | yes |
| RTMPose Hand5 (`top_down/rtmpose/m_hand5_256x256`) | top-down, SimCC | Hand-21 | ONNX Runtime, Triton | Apache-2.0 | COCO-WholeBody hands, OneHand10K, FreiHAND, RHD, Halpe hands; AIC, COCO and ImageNet-1K initialization | yes |
| RTMW (`top_down/rtmw/*`) | top-down, SimCC | COCO-WholeBody 133 | ONNX Runtime, Triton | Apache-2.0 | Cocktail14, including 300W (no commercial use) | yes |
| DWPose (`top_down/dwpose/*`) | top-down, SimCC | COCO-WholeBody 133 | ONNX Runtime, Triton | Apache-2.0 | COCO-WholeBody, UBody; AIC, COCO and ImageNet-1K initialization | yes |
| RTMO (`bottom_up/rtmo/*`) | one-stage | COCO-17 | ONNX Runtime, Triton | Apache-2.0 | COCO, AIC, CrowdPose, MPII, JHMDB, Halpe, PoseTrack18 | yes |
| MotionBERT (`lifting/motionbert/*`) | 2D-to-3D lifting | Human3.6M-17 | PyTorch | Apache-2.0 | Human3.6M, AMASS (no commercial use), PoseTrack18, InstaVariety | yes |

Every checkpoint is pinned by SHA-256 in [weights/](src/pose_estimation/weights/README.md) and has a preset in
[config/](src/pose_estimation/config/README.md); its `model_downloader.ModelWeights` declares the weights license
and the training datasets whose terms join it, and the `license_kit.UsePolicy` of a `ModelDownloader` is checked
before anything is downloaded. Local weights, named by path, are checked against the `weights_license` of their
section (an SPDX identifier of `license_kit.License`, e.g. `weights_license: Apache-2.0`), or as undeclared when it
is `null`: a use that needs any permission is then refused unless the policy accepts unspecified uses. Catalog
weights declare their own licensing, so `weights_license` stays `null` for them. Not included yet: Sapiens and Sapiens2 (Goliath-308 layout, custom license),
DETRPose and RF-DETR keypoints, HRNet, YOLO-pose (AGPL-3.0), VideoPose3D and mesh recovery.

Top-down estimators take persons in two ways, each in a NumPy and a tensor form, and batch every person of every
image into chunked model calls:

```python
from geometry import Box2DFormat, Boxes2D

from pose_estimation import TOP_DOWN_PRESETS, TopDownMethod

estimator = TOP_DOWN_PRESETS.load(TopDownMethod.RTMPOSE, "m_body7_256x192").build()
# Whole images and person boxes in any format, packed image after image as a detection batch holds them.
poses = estimator.estimate_boxes(images, Boxes2D.register(boxes_xywh, Box2DFormat.XYWH), offsets=offsets)
poses.image(0)  # PoseBatch of the first image, in its pixels
# Person crops cut out by the caller: crop pixels, or image pixels with a CropPlacement.
crop_poses = estimator.estimate_crops(crops, placement)
```

### Body parts

Name the body parts you need in the settings of an estimator or the lifter; nobody has to know a keypoint index:

```yaml
top_down:
  layout: coco_wholebody_133
  body_parts: [face, right_hand]  # [] returns every keypoint
```

```bash
python app.py config@_global_=top_down/rtmw/x_l_cocktail14_384x288 'top_down.body_parts=[face,right_hand]'
pose-estimate --preset top_down/rtmw/x_l_cocktail14_384x288 --body-parts face right_hand \
    --boxes-directory boxes --output-directory poses images/
```

```python
poses.image(0).select("right_hand_wrist")  # by name, also in narrowed results
poses.image(0).select(BodyPart.FACE)
```

The results hold the union of the named parts in the order of the layout, whatever the order in the list; the skeleton
keeps the edges between them, and the visualizer draws them as in the whole skeleton. The model still estimates every
keypoint, so the coordinates are the same and nothing gets faster; person scores and boxes are those of the whole
person. The lifter needs all 17 keypoints as its input, so set `body_parts` on the lifter to narrow its 3D output, not
on the estimator before it. An unknown name, or a part the layout lacks, is reported before any weights are
downloaded.

| Layout | Body parts |
| ------ | ---------- |
| `coco_17` | `body`, `upper_body`, `lower_body`, `head`, `torso`, `arms`, `left_arm`, `right_arm`, `legs`, `left_leg`, `right_leg` |
| `coco_wholebody_133` | `body`, `upper_body`, `lower_body`, `head`, `torso`, `arms`, `left_arm`, `right_arm`, `hands`, `left_hand`, `right_hand`, `legs`, `left_leg`, `right_leg`, `feet`, `left_foot`, `right_foot`, `face`, `jawline`, `right_eyebrow`, `left_eyebrow`, `nose`, `right_eye`, `left_eye`, `mouth` |
| `halpe_26` | `body`, `upper_body`, `lower_body`, `head`, `torso`, `arms`, `left_arm`, `right_arm`, `legs`, `left_leg`, `right_leg`, `feet`, `left_foot`, `right_foot` |
| `mpii_16` | `body`, `upper_body`, `lower_body`, `head`, `torso`, `arms`, `left_arm`, `right_arm`, `legs`, `left_leg`, `right_leg` |
| `human36m_17` | `body`, `upper_body`, `lower_body`, `head`, `torso`, `arms`, `left_arm`, `right_arm`, `legs`, `left_leg`, `right_leg` |
| `openpose_body_25` | `body`, `upper_body`, `lower_body`, `head`, `torso`, `arms`, `left_arm`, `right_arm`, `legs`, `left_leg`, `right_leg`, `feet`, `left_foot`, `right_foot` |
| `hand_21` | `hand`, `thumb`, `index_finger`, `middle_finger`, `ring_finger`, `little_finger` |
| `face_68` | `face`, `jawline`, `right_eyebrow`, `left_eyebrow`, `nose`, `right_eye`, `left_eye`, `mouth` |

`body` is every keypoint of a layout, so for `coco_wholebody_133` it includes the face and the hands; the body alone is
`[torso, arms, legs, feet]`.

### Tensors on the device

On a GPU, keep images, boxes and results on the device; the tensor entry points return `PoseTensors` whose offsets
and image indices are computed without waiting for the host. Constants are uploaded once per device and host
inputs are copied through pinned memory; the host still waits where a size must be known (counting the persons
per image for the offsets, and the kept persons of RTMO):

```python
tensors = estimator.estimate_box_tensors(frames_cuda, boxes_cuda, Box2DFormat.XYXY, offsets_cuda)
tensors.coordinates  # (N, K, 2) on the device; tensors.to_packed() copies to NumPy
```

RTMO finds the persons itself, and MotionBERT lifts tracked Human3.6M poses:

```python
from pose_estimation import BOTTOM_UP_PRESETS, LIFTER_PRESETS, BottomUpMethod, LifterMethod

people = BOTTOM_UP_PRESETS.load(BottomUpMethod.RTMO, "m_body7_640x640").build().estimate_images(images)
lifted = LIFTER_PRESETS.load(LifterMethod.MOTIONBERT, "h36m").build().lift(sequence)
```

Every `build` takes the `ModelDownloader` that fetches, verifies and checks the weights; without one, weights are
downloaded with the default Hub settings and no use is checked:

```python
from dataclasses import replace

from hugging_face_account import HubSettings
from license_kit import IntendedUse, UsePolicy
from model_downloader import ModelDownloader

downloader = ModelDownloader(
    hub_settings=HubSettings(cache_directory="/data/hub", is_offline=True),
    use_policy=UsePolicy(intended_use=IntendedUse(is_commercial=True, ...)),
)
estimator = TOP_DOWN_PRESETS.load(TopDownMethod.RTMPOSE, "m_body7_256x192").build(downloader)
estimator.use_assessment  # what the use requires, such as attribution
```

Build everything from one Hydra or YAML config, with optional `model_downloader`, `use_policy` and `visualizer`
sections; every estimator loads its weights with the one downloader of the config:

```python
from pose_estimation import PoseConfig

config = PoseConfig.from_config(cfg)  # top_down / bottom_up / lifter, model_downloader, use_policy, visualizer
estimator = config.top_down.build(config.model_downloader)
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

Each section names its `method` and holds only that method's `parameters`, which are built into the method's
parameter dataclass and validated when the settings are made; omitted parameters take their defaults. The runtime
fields of InferenceEngine's `RuntimeSettings` (`device`, `precision`, `runtime`, `onnx_runtime`, `triton_url`,
`triton_protocol`) sit beside them in the section. `onnx_runtime.accelerator` chooses the hardware ONNX Runtime runs
on (`auto`, `tensorrt`, `cuda`, `coreml` or `cpu`), with the TensorRT, CUDA and Core ML options below it; the presets
write every option at its default:

```yaml
top_down:
  method: rtmpose
  parameters:
    simcc_split_ratio: 2.0
    simcc_score_rule: minimum
  weights: rtmpose-m-body7-256x192
  weights_license: null  # License of local weights only, e.g. Apache-2.0
  layout: coco_17
  body_parts: []  # Every keypoint, or names such as [right_arm, head]
  # input size, cropping, pixels, is_flip_test, max_batch_size, ...
  runtime: onnx
  onnx_runtime:
    accelerator: auto
    tensorrt: {is_fp16_enabled: false, ...}
```

With `pkg://pose_estimation` on Hydra's search path and `config@_global_` in the defaults list
([config/](src/pose_estimation/config/README.md)), any field is overridden from the command line:

```bash
python app.py config@_global_=top_down/rtmpose/m_body7_256x192 \
    top_down.parameters.simcc_score_rule=mean top_down.onnx_runtime.accelerator=tensorrt \
    top_down.onnx_runtime.tensorrt.is_fp16_enabled=true
pose-estimate --preset top_down/rtmpose/m_body7_256x192 --boxes-directory boxes --output-directory poses images/
```
