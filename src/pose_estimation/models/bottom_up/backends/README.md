# backends

## Overview

The choice of backend, and what only one bottom-up backend uses: its estimator and its parameters, the `parameters` section of `BottomUpSettings`.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](backend.py) | `BottomUpBackend`: Model family of a one-stage estimator, which finds persons and their keypoints in whole images at once. |
| [rtmo/](rtmo/README.md) | RTMO: its estimator, score thresholds and letterbox fill. |
