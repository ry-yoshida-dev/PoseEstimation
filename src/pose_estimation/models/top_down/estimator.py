from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from array_type import FloatArray, IndexArray, UInt8Array
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ChannelOrder
from inference_engine import GraphRuntime
from license_kit import UseAssessment

from ...images import ImageInput, ImageTensors, PixelNormalization, RgbConversion
from ...input_sampling import InputRegions, InputSampler
from ...keypoints import KeypointLayout
from ...poses import PackedPoseBatch
from ...runtime import PoseModel
from ...tensors import CoordinateDtype, DeviceConstant, HostUpload, PoseTensors
from .crop_keypoints import CropKeypoints
from .crop_placement import CropPlacement
from .crop_settings import CropSettings
from .keypoint_decoder import KeypointDecoder


class TopDownPoseEstimator(PoseModel):
    """
    Estimates the keypoints of persons one crop at a time: ViTPose, RTMPose, RTMW and DWPose.

    Two entry points take the persons, each in a NumPy and a tensor form:

    - ``estimate_boxes`` / ``estimate_box_tensors``: whole images with person boxes of any ``Box2DFormat``, packed
      over all images with the image of each box. The estimator turns each box into a padded crop region of the
      input's aspect ratio (mmpose ``GetBBoxCenterScale`` and ``TopdownAffine``), samples the crops of all images,
      and returns keypoints in the original images.
    - ``estimate_crops`` / ``estimate_crop_tensors``: person crops the caller already cut out, one person each. Each
      crop is treated as an image whose box is the whole crop, as mmpose's ``inference_topdown`` does without boxes,
      and keypoints come back in crop pixels, or in the original images when a ``CropPlacement`` says where the
      crops came from.

    Both run the same steps: crop regions, sampling, normalization, the model on batches of at most
    ``max_batch_size`` inputs taken across all images, and decoding, every step on the device the model runs on and
    vectorized over the batch. The NumPy forms return a host ``PackedPoseBatch``, the tensor forms a device
    ``PoseTensors``.

    The tensor forms never make the host wait for the device, except where the graph runtime itself does (ONNX
    Runtime and Triton return their outputs after the run): host values are uploaded through pinned memory, constants
    such as the flip permutation are uploaded once per device, and sizes enter as Python numbers. CPU ``offsets`` are
    checked on the host; device ``offsets`` are not checked, which would need a copy back. The NumPy forms end with
    the copy of the results to the host.

    Parameters
    ----------
    graph : GraphRuntime
        Model taking normalized crops of shape (M, 3, H, W) as its only input.
    decoder : KeypointDecoder
        Decoder of the model's outputs.
    layout : KeypointLayout
        Keypoint layout of the results: the layout the model predicts, or a restriction of it to body parts, to which
        the keypoints are narrowed on the device after decoding. Person scores and boxes stay those of the person.
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    normalization : PixelNormalization
        Mean, standard deviation and channel order of the model's inputs.
    cropping : CropSettings
        Padding, pixel alignment and host sampler of the crops.
    is_flip_test : bool
        Whether every crop also runs mirrored and the outputs are averaged.
    max_batch_size : int
        Most inputs per model call, mirrored ones included.
    use_assessment : UseAssessment | None
        Assessment of the intended use of the weights, when a use policy was checked.

    Raises
    ------
    ValueError
        If the graph does not take exactly one input, lacks an output the decoder reads, a size is not positive, or
        ``max_batch_size`` is below 2 with flip test.
    """

    def __init__(
        self,
        *,
        graph: GraphRuntime,
        decoder: KeypointDecoder,
        layout: KeypointLayout,
        input_width: int,
        input_height: int,
        normalization: PixelNormalization,
        cropping: CropSettings,
        is_flip_test: bool = False,
        max_batch_size: int = 64,
        use_assessment: UseAssessment | None = None,
    ) -> None:
        if len(graph.input_names) != 1:
            raise ValueError(f"top-down graphs take one input. got {graph.input_names}")
        missing: set[str] = set(decoder.output_names) - set(graph.output_names)
        if missing:
            raise ValueError(f"the graph lacks the outputs {sorted(missing)} the decoder reads.")
        if input_width <= 0 or input_height <= 0:
            raise ValueError(f"the input size must be positive. got {input_width}x{input_height}")
        if max_batch_size < (2 if is_flip_test else 1):
            raise ValueError(f"max_batch_size is too small. got {max_batch_size}")
        super().__init__(graph, layout, use_assessment)
        self._decoder: KeypointDecoder = decoder
        self._input_width: int = input_width
        self._input_height: int = input_height
        self._normalization: PixelNormalization = normalization
        self._padding: float = cropping.padding
        self._sampler: InputSampler = InputSampler(input_width, input_height, cropping.alignment, cropping.sampler)
        self._is_flip_test: bool = is_flip_test
        self._max_batch_size: int = max_batch_size
        self._flip_indices: DeviceConstant = DeviceConstant(
            tuple(int(index) for index in self.model_layout.flip_permutation), (self.model_layout.size,)
        )

    def estimate_boxes(
        self,
        images: Sequence[ImageInput],
        boxes: Boxes2D,
        offsets: IndexArray | None = None,
        box_scores: FloatArray | None = None,
    ) -> PackedPoseBatch:
        """
        Estimate the poses of persons given by boxes in whole images.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Images, PIL or image containers, of any sizes.
        boxes : Boxes2D
            Person boxes of all images in any format, shape (N, 4), image after image, as a packed detection batch
            holds them.
        offsets : IndexArray | None
            First box of each image, shape (B + 1,), non-decreasing from 0 to N: image ``b`` owns boxes
            ``offsets[b]:offsets[b + 1]``. None when there is one image.
        box_scores : FloatArray | None
            Detection score of each box, shape (N,), kept as the person scores.

        Returns
        -------
        PackedPoseBatch
            One pose per box, in box order, with keypoints and XYXY boxes in image pixels.

        Raises
        ------
        ValueError
            If there are no images, the offsets are missing for several images or malformed, or a shape is wrong.
        """
        arrays: list[UInt8Array] = [RgbConversion.to_array(image) for image in images]
        values: FloatArray = np.asarray(boxes.value, dtype=np.float64).reshape(-1, 4)
        indices: IndexArray = self._host_indices(offsets, len(arrays), values.shape[0])
        scores: FloatArray | None = self._host_scores(box_scores, values.shape[0])
        poses: PoseTensors = self._estimate_arrays(arrays, values, boxes.box_format, indices, scores)
        return poses.to_packed()

    def estimate_crops(self, crops: Sequence[ImageInput], placement: CropPlacement | None = None) -> PackedPoseBatch:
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
        PackedPoseBatch
            One pose per crop, in crop order; with a placement, in the images the placement describes.

        Raises
        ------
        ValueError
            If the placement does not have one map per crop.
        """
        arrays: list[UInt8Array] = [RgbConversion.to_array(crop) for crop in crops]
        sizes: FloatArray = np.asarray([(array.shape[1], array.shape[0]) for array in arrays], dtype=np.float64)
        whole: FloatArray = np.concatenate((np.zeros_like(sizes), sizes), axis=1).reshape(-1, 4)
        indices: IndexArray = np.arange(len(arrays), dtype=np.intp)
        poses: PoseTensors = self._estimate_arrays(arrays, whole, Box2DFormat.XYXY, indices, None)
        return (poses if placement is None else self._place(poses, placement)).to_packed()

    def estimate_box_tensors(
        self,
        images: torch.Tensor | Sequence[torch.Tensor],
        boxes: torch.Tensor,
        box_format: Box2DFormat,
        offsets: torch.Tensor,
        box_scores: torch.Tensor | None = None,
        channel_order: ChannelOrder = ChannelOrder.RGB,
    ) -> PoseTensors:
        """
        Estimate the poses of persons given by boxes in whole images, on the device, without host copies.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor]
            Images of shape (3, H, W) of any sizes, or one tensor (B, 3, H, W), on the 0-255 scale, ``uint8`` or
            floating point; moved to the model's device when elsewhere.
        boxes : torch.Tensor
            Floating-point person boxes of all images, shape (N, 4), image after image, on any device; the result holds
            them in float64, or float32 on devices without float64 such as MPS.
        box_format : Box2DFormat
            Layout of the columns of ``boxes``.
        offsets : torch.Tensor
            Integer first box of each image, shape (B + 1,), non-decreasing from 0 to N, on any device. On the CPU
            they are checked; on other devices they are not, which would make the host wait.
        box_scores : torch.Tensor | None
            Detection score of each box, shape (N,), kept as the person scores.
        channel_order : ChannelOrder
            Channel order of the images.

        Returns
        -------
        PoseTensors
            One pose per box, in box order, with keypoints in image pixels and the boxes as given.

        Raises
        ------
        ValueError
            If a shape is wrong, or CPU offsets are malformed.
        """
        device: torch.device = self.device
        stack: torch.Tensor | list[torch.Tensor] = self._move_images(images, device)
        image_count: int = int(stack.shape[0]) if isinstance(stack, torch.Tensor) else len(stack)
        count: int = int(boxes.shape[0])
        if tuple(offsets.shape) != (image_count + 1,):
            raise ValueError(f"offsets must have shape ({image_count + 1},). got {tuple(offsets.shape)}")
        if offsets.device.type == "cpu":
            self._host_indices(offsets.numpy().astype(np.intp), image_count, count)
        if box_scores is not None and tuple(box_scores.shape) != (count,):
            raise ValueError(f"box_scores must have shape ({count},). got {tuple(box_scores.shape)}")
        dtype: torch.dtype = CoordinateDtype.of(device)
        device_offsets: torch.Tensor = HostUpload.move(offsets, device, torch.int64)
        rows: torch.Tensor = torch.arange(count, dtype=torch.int64, device=device)
        indices: torch.Tensor = torch.searchsorted(device_offsets[1:], rows, right=True)
        device_boxes: torch.Tensor = HostUpload.move(boxes, device, dtype)
        regions: InputRegions = InputRegions.from_boxes(
            device_boxes, box_format, self._padding, self._input_width, self._input_height
        )
        coordinates, scores, is_valid = self._estimate_regions(regions, indices, channel_order, images=stack)
        return PoseTensors(
            layout=self._layout,
            coordinates=coordinates,
            scores=scores,
            is_valid=is_valid,
            offsets=device_offsets,
            image_sizes=self._sizes_of(stack),
            boxes=device_boxes,
            box_format=box_format,
            person_scores=None if box_scores is None else HostUpload.move(box_scores, device, dtype),
        )

    def estimate_crop_tensors(
        self,
        crops: torch.Tensor | Sequence[torch.Tensor],
        placement: CropPlacement | None = None,
        channel_order: ChannelOrder = ChannelOrder.RGB,
    ) -> PoseTensors:
        """
        Estimate the pose of the person of each crop, on the device, without host copies.

        Parameters
        ----------
        crops : torch.Tensor | Sequence[torch.Tensor]
            Person crops of shape (3, H, W) of any sizes, or one tensor (N, 3, H, W), on the 0-255 scale.
        placement : CropPlacement | None
            Where the crops came from; None returns keypoints in crop pixels, one image per crop.
        channel_order : ChannelOrder
            Channel order of the crops.

        Returns
        -------
        PoseTensors
            One pose per crop, in crop order; with a placement, in the images the placement describes.
        """
        device: torch.device = self.device
        stack: torch.Tensor | list[torch.Tensor] = self._move_images(crops, device)
        sizes: tuple[tuple[int, int], ...] = self._sizes_of(stack)
        dtype: torch.dtype = CoordinateDtype.of(device)
        extents: torch.Tensor
        if isinstance(stack, torch.Tensor):
            extents = torch.empty((len(sizes), 2), dtype=dtype, device=device)
            extents[:, 0] = float(stack.shape[3])
            extents[:, 1] = float(stack.shape[2])
        else:
            extents = HostUpload.tensor([[float(width), float(height)] for width, height in sizes], dtype, device)
        whole: torch.Tensor = torch.cat((torch.zeros_like(extents), extents), dim=1)
        indices: torch.Tensor = torch.arange(len(sizes), dtype=torch.int64, device=device)
        regions: InputRegions = InputRegions.from_boxes(
            whole, Box2DFormat.XYXY, self._padding, self._input_width, self._input_height
        )
        coordinates, scores, is_valid = self._estimate_regions(regions, indices, channel_order, images=stack)
        poses: PoseTensors = PoseTensors(
            layout=self._layout,
            coordinates=coordinates,
            scores=scores,
            is_valid=is_valid,
            offsets=PoseTensors.offsets_of(indices, len(sizes)),
            image_sizes=sizes,
            boxes=whole,
        )
        return poses if placement is None else self._place(poses, placement)

    def _estimate_arrays(
        self,
        arrays: list[UInt8Array],
        boxes: FloatArray,
        box_format: Box2DFormat,
        image_indices: IndexArray,
        box_scores: FloatArray | None,
    ) -> PoseTensors:
        device: torch.device = self.device
        region_device: torch.device = self._sampler.region_device(device)
        regions: InputRegions = InputRegions.from_boxes(
            HostUpload.tensor(boxes, CoordinateDtype.of(region_device), region_device),
            box_format,
            self._padding,
            self._input_width,
            self._input_height,
        )
        indices: torch.Tensor = HostUpload.tensor(image_indices, torch.int64, region_device)
        if self._sampler.is_host_sampled:
            located = self._estimate_regions(regions, indices, ChannelOrder.RGB, host_images=arrays)
        else:
            located = self._estimate_regions(
                regions, indices, ChannelOrder.RGB, images=ImageTensors.from_arrays(arrays, device)
            )
        coordinates, scores, is_valid = located
        # Host-sampled regions are float64 on the CPU; MPS has no float64, so results take the device's dtype.
        dtype: torch.dtype = CoordinateDtype.of(device)
        return PoseTensors(
            layout=self._layout,
            coordinates=coordinates.to(device, dtype),
            scores=scores,
            is_valid=is_valid,
            offsets=PoseTensors.offsets_of(HostUpload.tensor(image_indices, torch.int64, device), len(arrays)),
            image_sizes=tuple((int(array.shape[1]), int(array.shape[0])) for array in arrays),
            boxes=HostUpload.tensor(boxes, dtype, device),
            box_format=box_format,
            person_scores=None if box_scores is None else HostUpload.tensor(box_scores, dtype, device),
        )

    def _estimate_regions(
        self,
        regions: InputRegions,
        image_indices: torch.Tensor,
        channel_order: ChannelOrder,
        *,
        images: torch.Tensor | Sequence[torch.Tensor] | None = None,
        host_images: list[UInt8Array] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device: torch.device = self.device
        if len(regions) == 0:
            keypoints: int = self._layout.size
            return (
                torch.empty((0, keypoints, 2), dtype=CoordinateDtype.of(device), device=device),
                torch.empty((0, keypoints), dtype=torch.float32, device=device),
                torch.empty((0, keypoints), dtype=torch.bool, device=device),
            )
        step: int = self._max_batch_size // 2 if self._is_flip_test else self._max_batch_size
        coordinates: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        validity: list[torch.Tensor] = []
        for start in range(0, len(regions), step):
            rows: slice = slice(start, start + step)
            chunk: InputRegions = InputRegions(center=regions.center[rows], scale=regions.scale[rows])
            crops: torch.Tensor = self._sampler.sample(
                chunk, image_indices[rows], device, images=images, host_images=host_images
            )
            located: CropKeypoints = self._infer(crops, channel_order)
            target: torch.device = located.fractions.device
            placed: InputRegions = InputRegions(
                center=HostUpload.move(chunk.center, target, CoordinateDtype.of(target)),
                scale=HostUpload.move(chunk.scale, target, CoordinateDtype.of(target)),
            )
            coordinates.append(placed.to_image(self._narrow(located.fractions, 1)))
            scores.append(self._narrow(located.scores, 1))
            validity.append(self._narrow(located.is_valid, 1))
        return torch.cat(coordinates), torch.cat(scores), torch.cat(validity)

    def _infer(self, crops: torch.Tensor, channel_order: ChannelOrder) -> CropKeypoints:
        pixels: torch.Tensor = self._normalization.apply(crops, channel_order)
        count: int = int(pixels.shape[0])
        if self._is_flip_test:
            pixels = torch.cat((pixels, pixels.flip(-1)))
        outputs: dict[str, torch.Tensor] = self._graph.run_tensors({self._graph.input_names[0]: pixels})
        selected: dict[str, torch.Tensor] = {name: outputs[name] for name in self._decoder.output_names}
        if self._is_flip_test:
            flip_indices: torch.Tensor = self._flip_indices.on(
                selected[self._decoder.output_names[0]].device, torch.int64
            )
            selected = self._decoder.average_flipped(
                {name: values[:count] for name, values in selected.items()},
                {name: values[count:] for name, values in selected.items()},
                flip_indices,
            )
        return self._decoder.decode(selected)

    def _place(self, poses: PoseTensors, placement: CropPlacement) -> PoseTensors:
        if len(placement) != len(poses):
            raise ValueError(f"the placement must have one map per crop. got {len(placement)} for {len(poses)}")
        device: torch.device = poses.device
        dtype: torch.dtype = poses.coordinates.dtype
        matrices: torch.Tensor = HostUpload.tensor(placement.crop_to_image, dtype, device)
        linear: torch.Tensor = matrices[:, :, :2]
        coordinates: torch.Tensor = torch.einsum("nij,nkj->nki", linear, poses.coordinates) + matrices[:, None, :, 2]
        corners: torch.Tensor | None = None
        boxes: torch.Tensor | None = poses.boxes_in(Box2DFormat.XYXY)
        if boxes is not None:
            # The maps take pixel centers; box edges lie half a pixel further out in both spaces, so an edge maps by
            # A e + t + (1/2, 1/2) - A (1/2, 1/2): for a slice, x1 + u f rather than x1 + (u + 1/2) f - 1/2.
            edge_translation: torch.Tensor = matrices[:, :, 2] + 0.5 - linear.sum(dim=2) * 0.5
            values: torch.Tensor = boxes.to(dtype)
            x1, y1, x2, y2 = values.unbind(dim=1)
            points: torch.Tensor = torch.stack((x1, y1, x2, y1, x2, y2, x1, y2), dim=1).reshape(-1, 4, 2)
            mapped: torch.Tensor = torch.einsum("nij,nkj->nki", linear, points) + edge_translation[:, None, :]
            corners = torch.cat((mapped.amin(dim=1), mapped.amax(dim=1)), dim=1)
        indices: torch.Tensor = HostUpload.tensor(placement.image_indices, torch.int64, device)
        sizes: tuple[tuple[int, int], ...] = tuple(
            (int(round(width)), int(round(height))) for width, height in np.asarray(placement.image_sizes)
        )
        return PoseTensors(
            layout=poses.layout,
            coordinates=coordinates,
            scores=poses.scores,
            is_valid=poses.is_valid,
            offsets=PoseTensors.offsets_of(indices, len(sizes)),
            image_sizes=sizes,
            boxes=corners,
            person_scores=poses.person_scores,
            pixel_origin=poses.pixel_origin,
        )

    @staticmethod
    def _move_images(
        images: torch.Tensor | Sequence[torch.Tensor], device: torch.device
    ) -> torch.Tensor | list[torch.Tensor]:
        if isinstance(images, torch.Tensor):
            return HostUpload.move(images, device)
        return [HostUpload.move(image, device) for image in images]

    @staticmethod
    def _sizes_of(images: torch.Tensor | Sequence[torch.Tensor]) -> tuple[tuple[int, int], ...]:
        if isinstance(images, torch.Tensor):
            return tuple((int(images.shape[3]), int(images.shape[2])) for _ in range(int(images.shape[0])))
        return tuple((int(image.shape[2]), int(image.shape[1])) for image in images)

    @staticmethod
    def _host_indices(offsets: IndexArray | None, image_count: int, count: int) -> IndexArray:
        if image_count == 0:
            raise ValueError("at least one image is needed.")
        if offsets is None:
            if image_count != 1:
                raise ValueError("offsets are needed for several images.")
            return np.zeros(count, dtype=np.intp)
        values: IndexArray = np.asarray(offsets)
        if values.shape != (image_count + 1,) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"offsets must be integers of shape ({image_count + 1},). got {values.shape}")
        if values[0] != 0 or values[-1] != count or np.any(np.diff(values) < 0):
            raise ValueError(f"offsets must be non-decreasing from 0 to {count}.")
        return np.repeat(np.arange(image_count, dtype=np.intp), np.diff(values))

    @staticmethod
    def _host_scores(box_scores: FloatArray | None, count: int) -> FloatArray | None:
        if box_scores is None:
            return None
        scores: FloatArray = np.asarray(box_scores, dtype=np.float64)
        if scores.shape != (count,):
            raise ValueError(f"box_scores must have shape ({count},). got {scores.shape}")
        return scores
