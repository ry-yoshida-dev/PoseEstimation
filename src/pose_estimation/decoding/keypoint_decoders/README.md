# keypoint_decoders

## Overview

The two output families of the supported top-down models.

## Components

| Component | Description |
| --------- | ----------- |
| [simcc.py](simcc.py) | `SimccKeypointDecoder`: argmax of the x and y SimCC vectors, `bin / split_ratio / input_size`. |
| [heatmap.py](heatmap.py) | `HeatmapKeypointDecoder`: heatmap argmax with optional DARK refinement, `x / (W - 1)` as in UDP. |
