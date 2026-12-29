from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np
import torch
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ImageBatch, ImageInput, ImageSizes
from image_tools import CropRegions, ImageSize, ResamplingCropper
from inference_engine import HostUploader, TensorRowGroups, widest_float_dtype

from ...coordinates import ImageCoordinateSpace
from ...results import PoseBatch
from ...results.tensors import PoseTensors
from ..input_sampler import InputSampler
from ..model import PoseModel
from .settings import BottomUpSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class RtmoPoseEstimator(PoseModel):
    """
    Runs RTMO, which finds every person of whole images together with their keypoints in one model call.

    Each image is scaled to fit the input and centered on a border of ``fill_value``, mmpose's ``BottomupResize``
    (``resize_mode='fit'``, non-UDP warp); the model returns at most ``N`` persons per image after its own
    non-maximum suppression, as boxes ``dets`` (x1, y1, x2, y2, score) and ``keypoints`` (x, y, score) in input
    pixels. Persons scoring above ``score_threshold`` are kept and mapped back to the images, as mmpose's
    ``BottomupPoseEstimator`` maps them. Boxes are clipped to the image, as ObjectDetection's are, and persons whose box
    is wholly outside it dropped; mmpose clips to the input, whose border is not part of the image. Keypoints are not
    clipped, since those of a person the image cuts off can be outside. The result holds the box, the score and the
    keypoints of a person in the same row, so it is the detection and the pose of an image at once.

    Every step runs on the device the model runs on, vectorized over the batch. The outputs of all batches are
    concatenated and the rows of the kept persons found once: that is the one place the host waits for the device, once
    per call, since the number of kept persons decides the result's size (besides ONNX Runtime and Triton returning
    their outputs after each run). ``estimate_images`` loads images as the batches need them, so the device never holds
    more than a few large ones.

    The model's own suppression drops persons below ``nms_score_threshold`` and pads every image's rows with filler
    rows scoring below it, which can be permuted across the images of a batch; ``score_threshold`` must therefore
    not be below it.

    Attributes
    ----------
    settings : BottomUpSettings
        Input, thresholds, batch size and the keypoints of the results.
    model : ModelRuntime
        Model taking normalized images of shape (B, 3, H, W) as its only input and returning ``dets`` and
        ``keypoints``.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.

    Raises
    ------
    ValueError
        If the model does not take exactly one input or lacks an output.
    """

    PERSONS_OUTPUT: ClassVar[str] = "dets"
    """Boxes and scores (x1, y1, x2, y2, score) in input pixels, shape (B, N, 5); named by mmdeploy's exports."""
    KEYPOINTS_OUTPUT: ClassVar[str] = "keypoints"
    """Keypoints (x, y, score) of the persons in input pixels, shape (B, N, K, 3)."""

    settings: BottomUpSettings

    def __post_init__(self) -> None:
        if len(self.model.input_names) != 1:
            raise ValueError(f"one-stage models take one input. got {self.model.input_names}")
        missing: set[str] = {self.PERSONS_OUTPUT, self.KEYPOINTS_OUTPUT} - set(self.model.output_names)
        if missing:
            raise ValueError(f"the model lacks the outputs {sorted(missing)}.")

    def estimate_images(self, images: Sequence[ImageInput]) -> PoseBatch[ImageCoordinateSpace]:
        """
        Find the persons of images and estimate their poses.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Images, PIL or image containers, of any sizes.

        Returns
        -------
        PoseBatch[ImageCoordinateSpace]
            The kept persons of all images, image after image, with their XYXY boxes and scores.

        Raises
        ------
        ValueError
            If there are no images, or one has more than 8 bits per channel.
        """
        return self._estimate(images).to_batch()

    def estimate_image_tensors(self, images: ImageBatch) -> PoseTensors:
        """
        Find the persons of images and estimate their poses, on the device.

        Parameters
        ----------
        images : ImageBatch
            Images of any sizes in RGB or BGR order; moved to the model's device when elsewhere.

        Returns
        -------
        PoseTensors
            The kept persons of all images, image after image, with their XYXY boxes and scores.

        Raises
        ------
        ValueError
            If there are no images.
        """
        return self._estimate(images.to(self.device))

    @cached_property
    def _sampler(self) -> InputSampler:
        return InputSampler(
            cropper=ResamplingCropper(
                size=ImageSize(width=self.settings.input_width, height=self.settings.input_height),
                library=InputSampler.sampling_library(self.settings.sampler, self.device),
                fill_value=self.settings.parameters.fill_value,
            ),
            channel_order=self.settings.channel_order,
            normalization=None,
        )

    def _estimate(self, images: ImageBatch | Sequence[ImageInput]) -> PoseTensors:
        if len(images) == 0:
            raise ValueError("at least one image is needed.")
        device: torch.device = self.device
        size: ImageSize = self._sampler.cropper.size
        host_sizes: ImageSizes = images.sizes if isinstance(images, ImageBatch) else InputSampler.host_sizes(images)
        sizes: torch.Tensor = images.device_sizes if isinstance(images, ImageBatch) else torch.from_numpy(host_sizes)
        spaces: tuple[ImageCoordinateSpace, ...] = ImageCoordinateSpace.of_sizes(host_sizes)
        regions: CropRegions = CropRegions.letterbox(sizes.to(widest_float_dtype(sizes.device)), size)
        chunks: list[tuple[torch.Tensor, ...]] = []
        step: int = self.settings.execution.batch_size
        starts: range = range(0, len(images), step)
        batches: Iterator[torch.Tensor] = (
            (self._sample_whole(images[start : start + step], regions[start : start + step]) for start in starts)
            if isinstance(images, ImageBatch)
            else self._sampler.iter_inputs(images, regions, np.arange(len(images)), step, device)
        )
        for start, inputs in zip(starts, batches, strict=True):
            outputs: dict[str, torch.Tensor] = self.model.run_tensors({self.model.input_names[0]: inputs})
            chunks.append(
                self._persons(
                    InputSampler.move_regions(regions[start : start + step], device),
                    start,
                    outputs[self.PERSONS_OUTPUT],
                    outputs[self.KEYPOINTS_OUTPUT],
                )
            )
        boxes, person_scores, coordinates, scores, image_indices = (
            torch.cat(parts) for parts in zip(*chunks, strict=True)
        )
        limits: torch.Tensor = HostUploader.move(sizes, device, boxes.dtype)[image_indices]
        clipped: Boxes2D[torch.Tensor] = Boxes2D(boxes, Box2DFormat.XYXY).clipped(limits[:, 0], limits[:, 1])
        is_kept: torch.Tensor = (person_scores > self.settings.parameters.score_threshold) & clipped.is_valid()
        # The host waits here, once per call, for the number of persons.
        kept: torch.Tensor = is_kept.nonzero().squeeze(1)
        kept_scores: torch.Tensor = scores[kept].float()
        return PoseTensors(
            layout=self.layout,
            coordinates=coordinates[kept],
            scores=kept_scores,
            is_valid=torch.ones_like(kept_scores, dtype=torch.bool),
            row_groups=TensorRowGroups.from_group_indices(image_indices[kept], len(images)),
            spaces=spaces,
            boxes=clipped[kept],
            person_scores=person_scores[kept].float(),
        )

    def _sample_whole(self, images: ImageBatch, regions: CropRegions) -> torch.Tensor:
        own_images: torch.Tensor = torch.arange(len(images), dtype=torch.int64, device=images.device)
        return self._sampler.sample(images, regions, own_images, self.device)

    def _persons(
        self, regions: CropRegions, first_image: int, detections: torch.Tensor, keypoints: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """
        Boxes, scores, keypoints, keypoint scores and image of every row a model call returned, one row per person.
        """
        keypoint_count: int = self.model_layout.size
        if detections.ndim != 3 or detections.shape[2] != 5:
            raise ValueError(f"dets must have shape (B, N, 5). got {tuple(detections.shape)}")
        images, persons = int(detections.shape[0]), int(detections.shape[1])
        if tuple(keypoints.shape) != (images, persons, keypoint_count, 3):
            raise ValueError(f"keypoints must have shape (B, N, {keypoint_count}, 3). got {tuple(keypoints.shape)}")
        size: ImageSize = self._sampler.cropper.size
        detections = detections.to(self.device)
        keypoints = self._narrow(keypoints.to(self.device), 2)
        boxes: torch.Tensor = regions.boxes_to_image(detections[..., :4], size)
        coordinates: torch.Tensor = regions.points_to_image(keypoints[..., :2].flatten(1, 2), size)
        image_indices: torch.Tensor = torch.arange(first_image, first_image + images, device=self.device)
        return (
            boxes.reshape(-1, 4),
            detections[..., 4].reshape(-1),
            coordinates.reshape(-1, self.layout.size, 2),
            keypoints[..., 2].flatten(0, 1),
            image_indices.repeat_interleave(persons),
        )
