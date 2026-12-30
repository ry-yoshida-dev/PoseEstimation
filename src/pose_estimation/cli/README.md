# cli

## Overview

The `pose-estimate` command: estimate 2D poses in image files and write one JSON file per image, with XYXY boxes and keypoints in image pixels, and optionally a drawing. Top-down presets read person boxes from the JSON files `object-detect` writes, in any box format they state; images without a box file are reported and skipped, and unusable box files, directories that cannot be written to, and directories in which a written file would replace an image, a box file or the file of another image are refused before the model is loaded. With RTMW3D, the JSON files also hold the depth of every keypoint from the hips, and `--spatial-drawing-directory` receives drawings of the 3D poses. `--body-parts` keeps only the named parts of every pose.

## Components

| Component | Description |
| --------- | ----------- |
| [box_file_reader.py](box_file_reader.py) | `BoxFileReader`: Reads the person boxes `pose-estimate` gives a top-down estimator from `object-detect`'s JSON files. |
| [command.py](command.py) | `EstimateCommand`: The `pose-estimate` command: estimates the 2D poses of persons in image files and directories. |

## Examples

```bash
object-detect --preset rt_detr/r50vd --classes person --output-directory boxes images/
pose-estimate --preset top_down/rtmpose/m_body7_256x192 --boxes-directory boxes --output-directory poses --drawing-directory drawings images/
pose-estimate --preset bottom_up/rtmo/m_body7_640x640 --output-directory poses images/
pose-estimate --preset top_down/rtmpose/rtmw_x_l_cocktail14_384x288 --boxes-directory boxes --body-parts face right_hand --output-directory poses images/
pose-estimate --preset top_down/rtmw3d/l_cocktail14_384x288 --boxes-directory boxes --output-directory poses --spatial-drawing-directory drawings_3d images/
```
