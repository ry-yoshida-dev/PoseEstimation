# config

## Overview

YAML presets of every catalog checkpoint, one per weights and named after them, in folders by kind of model and model family: `<group>/<family>/<name>.yaml`. Each file holds one section, `top_down`, `bottom_up` or `lifter`. Its `parameters` are those of the model family only; a `top_down` section names the family as its `backend`, an Enum value. Every field is written at the value the checkpoint was evaluated with or at its default, `null` for absent values, so a Hydra override of any of them needs no `+`; the one exception is RTMO's `nms_score_threshold`, a property of the exported model that `RtmoParameters` alone holds (override it with `+bottom_up.parameters.nms_score_threshold=...`). `weights` is a `model_downloader.WeightsSettings`: to use local weights, set `weights.name` to their path and `weights.license` to an SPDX identifier of `license_kit.License`; `license` is `null` in every preset, since catalog weights declare their own. The flip test is on, as every model but RTMW3D was evaluated; turn it off (`is_flip_test: false`) to halve the crops per person.

`execution` holds InferenceEngine's `RuntimeSettings`: `device`, `precision`, `batch_size` (most crops, images or clips per model call, mirrored ones included), `runtime`, `onnx_runtime`, `triton_url` and `triton_protocol`. `onnx_runtime` chooses the ONNX Runtime accelerator (`auto` follows `device`; `tensorrt`, `cuda`, `coreml`, `cpu`) and the options of each provider, all written out.

`body_parts` names the keypoints an estimator or the lifter returns, by body part: `[face, right_hand]` returns their union in layout order, `[]`, the value of every preset, returns every keypoint. The names each layout has are listed in the [README](../../../README.md#body-parts).

Load a preset with `TOP_DOWN_PRESETS.load("top_down/rtmpose/m_body7_256x192")` (and `BOTTOM_UP_PRESETS`, `LIFTER_PRESETS`), with `DictConfigHandler(cfg=cfg).build_dataclass(TopDownSettings, key="top_down")`, through `PoseConfig.from_config(cfg)`, or with `pose-estimate --preset top_down/rtmpose/m_body7_256x192`. In a Hydra config, add `pkg://pose_estimation` to `hydra.searchpath` and choose a preset with `config@_global_: top_down/rtmpose/m_body7_256x192` in the defaults list.

## Components

| Component | Group | Section |
| --------- | ----- | ------- |
| [top_down/](top_down/README.md) | ViTPose, RTMPose (with RTMW and DWPose), RTMW3D | `top_down` |
| [bottom_up/](bottom_up/README.md) | RTMO | `bottom_up` |
| [lifting/](lifting/README.md) | MotionBERT | `lifter` |

## Examples

```yaml
top_down:
  backend: rtmpose
  parameters:
    simcc_split_ratio: 2.0
    simcc_score_rule: minimum
    input_alignment: standard
  weights: {name: rtmpose-m-body7-256x192, license: null, revision: null, is_pickle_allowed: false}
  layout: coco_17
  body_parts: []
  input_width: 192
  input_height: 256
  cropping: {padding: 1.25, sampler: null}
  channel_order: rgb
  normalization: {mean: [123.675, 116.28, 103.53], standard_deviation: [58.395, 57.12, 57.375]}
  is_flip_test: true
  triton_model_name: null
  execution:
    device: auto
    precision: float32
    batch_size: 64
    runtime: onnx
    onnx_runtime: {accelerator: auto, tensorrt: {...}, cuda: {...}, coreml: {...}}
    triton_url: localhost:8000
    triton_protocol: http
```

```bash
python app.py top_down.execution.device=cuda top_down.execution.onnx_runtime.accelerator=tensorrt \
    top_down.execution.onnx_runtime.tensorrt.is_fp16_enabled=true top_down.parameters.simcc_score_rule=mean \
    'top_down.body_parts=[right_arm,head]'
```
