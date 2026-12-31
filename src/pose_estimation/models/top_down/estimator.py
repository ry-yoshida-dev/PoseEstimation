from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import override

import numpy as np
import torch
from array_type import FloatArray
from array_utility import RowGroups
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ImageBatch, ImageInput, ImageSizes
from image_tools import CropRegions, ImageSize, ResamplingCropper
from inference_engine import DeviceConstant, HostUploader, TensorRowGroups, widest_float_dtype

from ...coordinates import ImageCoordinateSpace
from ...results import PoseBatch
from ...results.tensors import PoseTensors
from ..input_sampler import InputSampler
from ..model import PoseModel
from .backends.keypoint_decoder import KeypointDecoder
from .crop_keypoints import CropKeypoints
from .crop_placement import CropPlacement
from .settings import TopDownSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class TopDownPoseEstimator(PoseModel):
    """
    Estimates the keypoints of persons one crop at a time: ViTPose, RTMPose, RTMW, DWPose and RTMW3D.

    Two entry points take the persons, each in a NumPy and a tensor form:

    - ``estimate_boxes`` / ``estimate_box_tensors``: whole images with the person boxes of all images. The estimator
      turns each box into a padded crop region of the input's aspect ratio (mmpose ``GetBBoxCenterScale`` and
      ``TopdownAffine``), samples the crops of all images, and returns keypoints in the original images.
    - ``estimate_crops`` / ``estimate_crop_tensors``: person crops the caller already cut out, one person each. Each
      crop is treated as an image whose box is the whole crop, as mmpose's ``inference_topdown`` does without boxes,
      and keypoints come back in crop pixels, or in the original images when a ``CropPlacement`` says where the
      crops came from.

    Row ``i`` of the result is always the person of box or crop ``i``: no row is dropped or moved, so detections,
    embeddings and poses of the same boxes share their rows. A box that shows no part of its image, because it is
    empty, not finite or outside the image, keeps its row, with every keypoint invalid.

    A model that also estimates depths, such as RTMW3D, returns them as ``relative_depths`` beside the 2D coordinates;
    ``SpatialPoseReconstructor`` turns both into 3D poses.

    Both run the same steps: crop regions, sampling, normalization, the model on batches of at most
    ``execution.batch_size`` inputs taken across all images, and decoding, every step on the device the model runs
    on and vectorized over the batch. The NumPy forms return a host ``PoseBatch``, the tensor forms a device
    ``PoseTensors``. The NumPy forms load images as the batches need them (``InputSampler.iter_inputs``), so the device
    never holds more than a few large ones; the tensor forms take images that are on the device as a whole.

    The tensor forms never make the host wait for the device, except where the model runtime itself does (ONNX
    Runtime and Triton return their outputs after the run). The NumPy forms end with the copy of the results to the
    host.

    Attributes
    ----------
    settings : TopDownSettings
        Input, cropping, flip test, batch size and the keypoints of the results.
    model : ModelRuntime
        Model taking normalized crops of shape (M, 3, H, W) as its only input.
    decoder : KeypointDecoder
        Decoder of the model's outputs.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.

    Raises
    ------
    ValueError
        If the model does not take exactly one input or lacks an output the decoder reads.
    """

    settings: TopDownSettings
    decoder: KeypointDecoder

    def __post_init__(self) -> None:
        if len(self.model.input_names) != 1:
            raise ValueError(f"top-down models take one input. got {self.model.input_names}")
        missing: set[str] = set(self.decoder.output_names) - set(self.model.output_names)
        if missing:
            raise ValueError(f"the model lacks the outputs {sorted(missing)} the decoder reads.")

    @property
    @override
    def has_relative_depths(self) -> bool:
        """
        Whether the results have ``relative_depths``, known before anything is estimated.

        Returns
        -------
        bool
            True for models that estimate depths, such as RTMW3D.
        """
        return self.decoder.is_depth_decoded

    def estimate_boxes(
        self,
        images: Sequence[ImageInput],
        boxes: Boxes2D[FloatArray],
        row_groups: RowGroups | None = None,
        box_scores: FloatArray | None = None,
    ) -> PoseBatch[ImageCoordinateSpace]:
        """
        Estimate the poses of persons given by boxes in whole images.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Images, PIL or image containers, of any sizes.
        boxes : Boxes2D[FloatArray]
            Person boxes of all images in any format, shape (N, 4), image after image, as a detector's batch holds
            them.
        row_groups : RowGroups | None
            Boxes of each image: group ``b`` holds the boxes of image ``b``. None when there is one image.
        box_scores : FloatArray | None
            Detection score of each box, shape (N,), kept as the person scores.

        Returns
        -------
        PoseBatch[ImageCoordinateSpace]
            One pose per box, in box order, with keypoints in image pixels and the boxes in their format.

        Raises
        ------
        ValueError
            If there are no images, one has more than 8 bits per channel, the row groups are missing for several images
            or do not divide the boxes among the images, a shape is wrong, or a box score is infinite.
        """
        if row_groups is None:
            if len(images) > 1:
                raise ValueError("row_groups are needed for several images.")
            row_groups = RowGroups.from_group_indices(np.zeros(len(boxes), dtype=np.int64), 1)
        if box_scores is not None and np.any(np.isinf(box_scores)):
            raise ValueError("box_scores must be finite, or NaN where unknown.")
        host: torch.device = torch.device("cpu")
        return self._estimate_boxes(
            images,
            Boxes2D(HostUploader.tensor(boxes.value, torch.float64, host), boxes.box_format),
            TensorRowGroups.from_row_groups(row_groups, host),
            None
            if box_scores is None
            else HostUploader.tensor(box_scores, widest_float_dtype(self.device), self.device),
        ).to_batch()

    def estimate_box_tensors(
        self,
        images: ImageBatch,
        boxes: Boxes2D[torch.Tensor],
        row_groups: TensorRowGroups,
        box_scores: torch.Tensor | None = None,
    ) -> PoseTensors:
        """
        Estimate the poses of persons given by boxes in whole images, on the device, without host copies.

        Parameters
        ----------
        images : ImageBatch
            Images of any sizes in RGB or BGR order; moved to the model's device when elsewhere.
        boxes : Boxes2D[torch.Tensor]
            Floating-point person boxes of all images in any format, shape (N, 4), image after image, on any device;
            the result holds them in ``float64``, or ``float32`` on devices without ``float64`` such as MPS.
        row_groups : TensorRowGroups
            Boxes of each image: group ``b`` holds the boxes of image ``b``. On any device.
        box_scores : torch.Tensor | None
            Detection score of each box, shape (N,), kept as the person scores.

        Returns
        -------
        PoseTensors
            One pose per box, in box order, with keypoints in image pixels and the boxes in their format.

        Raises
        ------
        ValueError
            If there are no images, or the row groups do not divide the boxes among the images.
        """
        device: torch.device = self.device
        dtype: torch.dtype = widest_float_dtype(device)
        return self._estimate_boxes(
            images.to(device),
            # The result holds copies, since the caller may change its own tensors in place.
            Boxes2D(HostUploader.move(boxes.value.detach(), device, dtype).clone(), boxes.box_format),
            row_groups.to(device),
            None if box_scores is None else HostUploader.move(box_scores.detach(), device, dtype).clone(),
        )

    def estimate_crops(
        self, crops: Sequence[ImageInput], placement: CropPlacement | None = None
    ) -> PoseBatch[ImageCoordinateSpace]:
        """
        Estimate the pose of the person of each crop.

        Parameters
        ----------
        crops : Sequence[ImageInput]
            Person crops of any sizes, one person each.
        placement : CropPlacement | None
            Where the crops came from; None returns keypoints in crop pixels, one image per crop.

        Returns
        -------
        PoseBatch[ImageCoordinateSpace]
            One pose per crop, in crop order; with a placement, in the images the placement describes.

        Raises
        ------
        ValueError
            If the placement does not have one map per crop, or a crop has more than 8 bits per channel.
        """
        return self._estimate_crops(crops, placement).to_batch()

    def estimate_crop_tensors(self, crops: ImageBatch, placement: CropPlacement | None = None) -> PoseTensors:
        """
        Estimate the pose of the person of each crop, on the device, without host copies.

        Parameters
        ----------
        crops : ImageBatch
            Person crops of any sizes in RGB or BGR order, one person each.
        placement : CropPlacement | None
            Where the crops came from; None returns keypoints in crop pixels, one image per crop.

        Returns
        -------
        PoseTensors
            One pose per crop, in crop order; with a placement, in the images the placement describes.

        Raises
        ------
        ValueError
            If the placement does not have one map per crop.
        """
        return self._estimate_crops(crops.to(self.device), placement)

    @cached_property
    def _sampler(self) -> InputSampler:
        return InputSampler(
            cropper=ResamplingCropper(
                size=ImageSize(width=self.settings.input_width, height=self.settings.input_height),
                alignment=self.decoder.input_alignment,
                library=InputSampler.sampling_library(self.settings.cropping.sampler, self.device),
            ),
            channel_order=self.settings.channel_order,
            normalization=self.settings.normalization,
        )

    @cached_property
    def _flip_indices(self) -> DeviceConstant:
        return DeviceConstant(self.model_layout.flip_permutation)

    def _estimate_crops(self, crops: ImageBatch | Sequence[ImageInput], placement: CropPlacement | None) -> PoseTensors:
        count: int = len(crops)
        if placement is not None and len(placement) != count:
            raise ValueError(f"the placement must have one map per crop. got {len(placement)} for {count}")
        sizes: torch.Tensor = (
            crops.device_sizes if isinstance(crops, ImageBatch) else torch.from_numpy(InputSampler.host_sizes(crops))
        )
        extents: torch.Tensor = sizes.to(widest_float_dtype(sizes.device))
        whole: torch.Tensor = torch.cat((torch.zeros_like(extents), extents), dim=1)
        one_each: TensorRowGroups = TensorRowGroups(torch.arange(count + 1, device=sizes.device), count)
        poses: PoseTensors = self._estimate_regions(crops, Boxes2D(whole, Box2DFormat.XYXY), one_each, None)
        return poses if placement is None else placement.apply(poses)

    def _estimate_boxes(
        self,
        images: ImageBatch | Sequence[ImageInput],
        boxes: Boxes2D[torch.Tensor],
        row_groups: TensorRowGroups,
        box_scores: torch.Tensor | None,
    ) -> PoseTensors:
        count: int = len(boxes)
        if len(images) == 0:
            raise ValueError("at least one image is needed.")
        if (row_groups.group_count, row_groups.row_count) != (len(images), count):
            raise ValueError(
                f"row_groups must divide {count} boxes among {len(images)} images. "
                + f"got {row_groups.row_count} among {row_groups.group_count}"
            )
        if box_scores is not None and tuple(box_scores.shape) != (count,):
            raise ValueError(f"box_scores must have shape ({count},). got {tuple(box_scores.shape)}")
        return self._estimate_regions(images, boxes, row_groups, box_scores)

    def _estimate_regions(
        self,
        images: ImageBatch | Sequence[ImageInput],
        boxes: Boxes2D[torch.Tensor],
        row_groups: TensorRowGroups,
        box_scores: torch.Tensor | None,
    ) -> PoseTensors:
        """
        Estimate one pose per box, given on the device of an image batch or, for images of the host, on the CPU.
        """
        device: torch.device = self.device
        host_sizes: ImageSizes = images.sizes if isinstance(images, ImageBatch) else InputSampler.host_sizes(images)
        sizes: torch.Tensor = images.device_sizes if isinstance(images, ImageBatch) else torch.from_numpy(host_sizes)
        spaces: tuple[ImageCoordinateSpace, ...] = ImageCoordinateSpace.of_sizes(host_sizes)
        image_indices: torch.Tensor = row_groups.group_indices
        is_visible: torch.Tensor = self._are_visible(boxes, sizes[image_indices])
        regions: CropRegions = CropRegions.from_boxes(boxes, self._sampler.cropper.size, self.settings.cropping.padding)
        # A box without a visible part runs through the model as an arbitrary region, since leaving it out would make
        # the host wait for the number of the others; its keypoints are marked invalid below.
        regions = CropRegions(
            center=torch.where(is_visible[:, None], regions.center, 0.0),
            scale=torch.where(is_visible[:, None], regions.scale, 1.0),
        )
        located: CropKeypoints = self._locate(images, regions, image_indices)
        is_visible = HostUploader.move(is_visible, device)[:, None]
        return PoseTensors(
            layout=self.layout,
            coordinates=InputSampler.move_regions(regions, device).fractions_to_image(located.fractions),
            scores=torch.where(is_visible, located.scores, 0.0),
            is_valid=located.is_valid & is_visible,
            row_groups=row_groups.to(device),
            spaces=spaces,
            boxes=Boxes2D(HostUploader.move(boxes.value, device, widest_float_dtype(device)), boxes.box_format),
            person_scores=box_scores,
            relative_depths=located.relative_depths,
        )

    @staticmethod
    def _are_visible(boxes: Boxes2D[torch.Tensor], sizes: torch.Tensor) -> torch.Tensor:
        limits: torch.Tensor = sizes.to(boxes.value.dtype)
        return boxes.is_valid() & boxes.clipped(limits[:, 0], limits[:, 1]).is_valid()

    def _locate(
        self, images: ImageBatch | Sequence[ImageInput], regions: CropRegions, image_indices: torch.Tensor
    ) -> CropKeypoints:
        device: torch.device = self.device
        keypoints: int = self.layout.size
        if len(regions) == 0:
            return CropKeypoints(
                fractions=torch.empty((0, keypoints, 2), dtype=torch.float32, device=device),
                scores=torch.empty((0, keypoints), dtype=torch.float32, device=device),
                is_valid=torch.empty((0, keypoints), dtype=torch.bool, device=device),
                relative_depths=torch.empty((0, keypoints), dtype=torch.float32, device=device)
                if self.has_relative_depths
                else None,
            )
        batch_size: int = self.settings.execution.batch_size
        step: int = batch_size // 2 if self.settings.is_flip_test else batch_size
        batches: Iterator[torch.Tensor] = (
            (
                self._sampler.sample(images, regions[rows], image_indices[rows], device)
                for rows in (slice(start, start + step) for start in range(0, len(regions), step))
            )
            if isinstance(images, ImageBatch)
            else self._sampler.iter_inputs(images, regions, image_indices.numpy(), step, device)
        )
        parts: list[CropKeypoints] = [self._infer(inputs) for inputs in batches]
        depths: list[torch.Tensor] = [part.relative_depths for part in parts if part.relative_depths is not None]
        return CropKeypoints(
            fractions=self._narrow(torch.cat([part.fractions for part in parts]), 1),
            scores=self._narrow(torch.cat([part.scores for part in parts]), 1),
            is_valid=self._narrow(torch.cat([part.is_valid for part in parts]), 1),
            relative_depths=self._narrow(torch.cat(depths), 1) if depths else None,
        )

    def _infer(self, inputs: torch.Tensor) -> CropKeypoints:
        count: int = int(inputs.shape[0])
        if self.settings.is_flip_test:
            inputs = torch.cat((inputs, inputs.flip(-1)))
        outputs: dict[str, torch.Tensor] = self.model.run_tensors({self.model.input_names[0]: inputs})
        selected: dict[str, torch.Tensor] = {name: outputs[name] for name in self.decoder.output_names}
        # Narrowing and mirroring index the keypoints, which would take those of another format without an error.
        expected: tuple[int, int] = (int(inputs.shape[0]), self.model_layout.size)
        for name, values in selected.items():
            if tuple(values.shape[:2]) != expected:
                raise ValueError(
                    f"{name} must start with {expected}, the crops and the keypoints of {self.model_layout.name}. "
                    + f"got shape {tuple(values.shape)}"
                )
        if self.settings.is_flip_test:
            flip_indices: torch.Tensor = self._flip_indices.on(
                selected[self.decoder.output_names[0]].device, torch.int64
            )
            selected = self.decoder.average_flipped(
                {name: values[:count] for name, values in selected.items()},
                {name: values[count:] for name, values in selected.items()},
                flip_indices,
            )
        return self.decoder.decode(selected)
