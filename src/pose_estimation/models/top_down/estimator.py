from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from array_type import FloatArray
from array_utility import RowGroups
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ImageBatch, ImageInput
from inference_engine import DeviceConstant, GraphRuntime, HostUpload, TensorRowGroups, WidestFloat
from license_kit import UseAssessment

from ...coordinates import ImageCoordinateSpace
from ...input_sampling import InputRegions, InputSampler, LoadedImages, PixelNormalization
from ...keypoints import KeypointLayout
from ...result import PoseBatch
from ...result.tensor import PoseTensors
from ...runtime import PoseModel
from .backends.keypoint_decoder import KeypointDecoder
from .crop_keypoints import CropKeypoints
from .crop_placement import CropPlacement
from .crop_settings import CropSettings


class TopDownPoseEstimator(PoseModel):
    """
    Estimates the keypoints of persons one crop at a time: ViTPose, RTMPose, RTMW and DWPose.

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

    Both run the same steps: crop regions, sampling, normalization, the model on batches of at most
    ``max_batch_size`` inputs taken across all images, and decoding, every step on the device the model runs on and
    vectorized over the batch. The NumPy forms return a host ``PoseBatch``, the tensor forms a device ``PoseTensors``.

    The tensor forms never make the host wait for the device, except where the graph runtime itself does (ONNX
    Runtime and Triton return their outputs after the run). The NumPy forms end with the copy of the results to the
    host.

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
        Padding of the person boxes and library cutting the crops.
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
        if max_batch_size < (2 if is_flip_test else 1):
            raise ValueError(f"max_batch_size is too small. got {max_batch_size}")
        super().__init__(graph, layout, use_assessment)
        self._decoder: KeypointDecoder = decoder
        self._padding: float = cropping.padding
        self._sampler: InputSampler = InputSampler(
            input_width, input_height, normalization, decoder.input_alignment, cropping.sampler
        )
        self._is_flip_test: bool = is_flip_test
        self._max_batch_size: int = max_batch_size
        self._flip_indices: DeviceConstant = DeviceConstant(self.model_layout.flip_permutation)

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
            If there are no images, the row groups are missing for several images or do not divide the boxes among the
            images, or a shape is wrong.
        """
        loaded: LoadedImages = self._sampler.load(images, self.device)
        if row_groups is None:
            if len(loaded) > 1:
                raise ValueError("row_groups are needed for several images.")
            row_groups = RowGroups.from_group_indices(np.zeros(len(boxes), dtype=np.int64), 1)
        region_device: torch.device = InputSampler.region_sizes(loaded).device
        values: torch.Tensor = HostUpload.tensor(boxes.value, WidestFloat.of(region_device), region_device)
        return self._estimate_boxes(
            loaded,
            Boxes2D(values, boxes.box_format),
            TensorRowGroups.from_row_groups(row_groups, region_device),
            None if box_scores is None else HostUpload.tensor(box_scores, WidestFloat.of(self.device), self.device),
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
        dtype: torch.dtype = WidestFloat.of(device)
        return self._estimate_boxes(
            images.to(device),
            Boxes2D(HostUpload.move(boxes.value, device, dtype), boxes.box_format),
            row_groups.to(device),
            None if box_scores is None else HostUpload.move(box_scores, device, dtype),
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
            If the placement does not have one map per crop.
        """
        return self._estimate_crops(self._sampler.load(crops, self.device), placement).to_batch()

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

    def _estimate_crops(self, crops: LoadedImages, placement: CropPlacement | None) -> PoseTensors:
        sizes: torch.Tensor = InputSampler.region_sizes(crops)
        count: int = len(crops)
        if placement is not None and len(placement) != count:
            raise ValueError(f"the placement must have one map per crop. got {len(placement)} for {count}")
        extents: torch.Tensor = sizes.to(WidestFloat.of(sizes.device))
        whole: torch.Tensor = torch.cat((torch.zeros_like(extents), extents), dim=1)
        one_each: TensorRowGroups = TensorRowGroups(torch.arange(count + 1, device=sizes.device), count)
        poses: PoseTensors = self._estimate_regions(crops, Boxes2D(whole, Box2DFormat.XYXY), one_each, None)
        return poses if placement is None else placement.apply(poses)

    def _estimate_boxes(
        self,
        images: LoadedImages,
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
        images: LoadedImages,
        boxes: Boxes2D[torch.Tensor],
        row_groups: TensorRowGroups,
        box_scores: torch.Tensor | None,
    ) -> PoseTensors:
        """
        Estimate one pose per box, given on the device of the image sizes.
        """
        device: torch.device = self.device
        image_indices: torch.Tensor = row_groups.group_indices
        is_visible: torch.Tensor = self._are_visible(boxes, InputSampler.region_sizes(images)[image_indices])
        regions: InputRegions = InputRegions.from_boxes(
            boxes, self._padding, self._sampler.input_width, self._sampler.input_height
        )
        # A box without a visible part runs through the model as an arbitrary region, since leaving it out would make
        # the host wait for the number of the others; its keypoints are marked invalid below.
        regions = InputRegions(
            center=torch.where(is_visible[:, None], regions.center, 0.0),
            scale=torch.where(is_visible[:, None], regions.scale, 1.0),
        )
        located: CropKeypoints = self._locate(images, regions, image_indices)
        is_visible = HostUpload.move(is_visible, device)[:, None]
        return PoseTensors(
            layout=self._layout,
            coordinates=regions.to(device).to_image(located.fractions),
            scores=torch.where(is_visible, located.scores, 0.0),
            is_valid=located.is_valid & is_visible,
            row_groups=row_groups.to(device),
            spaces=ImageCoordinateSpace.of_sizes(InputSampler.host_sizes(images)),
            boxes=Boxes2D(HostUpload.move(boxes.value, device, WidestFloat.of(device)), boxes.box_format),
            person_scores=box_scores,
        )

    @staticmethod
    def _are_visible(boxes: Boxes2D[torch.Tensor], sizes: torch.Tensor) -> torch.Tensor:
        limits: torch.Tensor = sizes.to(boxes.value.dtype)
        return boxes.is_valid() & boxes.clipped(limits[:, 0], limits[:, 1]).is_valid()

    def _locate(self, images: LoadedImages, regions: InputRegions, image_indices: torch.Tensor) -> CropKeypoints:
        device: torch.device = self.device
        keypoints: int = self._layout.size
        if len(regions) == 0:
            return CropKeypoints(
                fractions=torch.empty((0, keypoints, 2), dtype=torch.float32, device=device),
                scores=torch.empty((0, keypoints), dtype=torch.float32, device=device),
                is_valid=torch.empty((0, keypoints), dtype=torch.bool, device=device),
            )
        step: int = self._max_batch_size // 2 if self._is_flip_test else self._max_batch_size
        parts: list[CropKeypoints] = [
            self._infer(self._sampler.sample(images, regions[rows], image_indices[rows], device))
            for rows in (slice(start, start + step) for start in range(0, len(regions), step))
        ]
        return CropKeypoints(
            fractions=self._narrow(torch.cat([part.fractions for part in parts]), 1),
            scores=self._narrow(torch.cat([part.scores for part in parts]), 1),
            is_valid=self._narrow(torch.cat([part.is_valid for part in parts]), 1),
        )

    def _infer(self, inputs: torch.Tensor) -> CropKeypoints:
        count: int = int(inputs.shape[0])
        if self._is_flip_test:
            inputs = torch.cat((inputs, inputs.flip(-1)))
        outputs: dict[str, torch.Tensor] = self._graph.run_tensors({self._graph.input_names[0]: inputs})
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
