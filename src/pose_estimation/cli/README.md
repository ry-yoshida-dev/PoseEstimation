# cli

## Overview

The `pose-estimate` command: estimate 2D poses in image files and write one JSON file per image, with XYXY boxes and keypoints in image pixels, and optionally a drawing. Top-down presets read person boxes from the JSON files `object-detect` writes, in any box format they state.

## Components

| Component | Description |
| --------- | ----------- |
| [command.py](command.py) | `EstimateCommand`: argument parsing and the estimation loop. |
| [box_files.py](box_files.py) | `BoxFiles`: person boxes from per-image detection files. |
| [image_boxes.py](image_boxes.py) | `ImageBoxes`: the boxes, their format and scores of one image. |
| [image_files.py](image_files.py) | `ImageFiles`: image paths from files and directories, read upright. |

## Examples

```bash
object-detect --preset rt_detr/r50vd --classes person --output-directory boxes images/
pose-estimate --preset top_down/rtmpose/m_body7_256x192 --boxes-directory boxes --output-directory poses --drawing-directory drawings images/
pose-estimate --preset bottom_up/rtmo/m_body7_640x640 --output-directory poses images/
```
