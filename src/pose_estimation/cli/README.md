# cli

## Overview

The `pose-estimate` command: estimate 2D poses in image files and write one JSON file per image, with XYXY boxes and keypoints in image pixels, and optionally a drawing. Top-down presets read person boxes from the JSON files `object-detect` writes, in any box format they state. `--body-parts` keeps only the named parts of every pose.

## Components

| Component | Description |
| --------- | ----------- |
| [command.py](command.py) | `EstimateCommand`: The `pose-estimate` command: estimates the 2D poses of persons in image files and directories. |
| [box_files.py](box_files.py) | `BoxFiles`: Reads the person boxes `pose-estimate` gives a top-down estimator from `object-detect`'s JSON files. |
| [image_boxes.py](image_boxes.py) | `ImageBoxes`: Person boxes of one image, which `BoxFiles` reads and `pose-estimate` hands to a top-down estimator. |
| [image_files.py](image_files.py) | `ImageFiles`: Finds the images `pose-estimate` was given as files and directories, and reads them upright. |

## Examples

```bash
object-detect --preset rt_detr/r50vd --classes person --output-directory boxes images/
pose-estimate --preset top_down/rtmpose/m_body7_256x192 --boxes-directory boxes --output-directory poses --drawing-directory drawings images/
pose-estimate --preset bottom_up/rtmo/m_body7_640x640 --output-directory poses images/
pose-estimate --preset top_down/rtmw/x_l_cocktail14_384x288 --boxes-directory boxes --body-parts face right_hand --output-directory poses images/
```
