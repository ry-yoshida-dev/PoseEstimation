from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as functional
from array_type import UInt8Array
from geometry.planar import Box2DFormat
from image_container import ChannelOrder
from inference_engine import GraphRuntime
from license_kit import UseAssessment

from ...images import ImageInput, ImageTensors, PixelNormalization, RgbConversion
from ...input_sampling import InputAlignment, InputRegions, InputSampler, SamplingLibrary
from ...keypoints import KeypointLayout
from ...poses import PackedPoseBatch
from ...runtime import PoseModel
from ...tensors import CoordinateDtype, HostUpload, PoseTensors


class BottomUpPoseEstimator(PoseModel):
    """
    Finds every person of whole images together with their keypoints, one model call per batch of images: RTMO.

    Each image is scaled to fit the input and centered on a border of ``fill_value``, mmpose's ``BottomupResize``
    (``resize_mode='fit'``, non-UDP warp); the graph returns at most ``N`` persons per image after its own
    non-maximum suppression, as boxes ``dets`` (x1, y1, x2, y2, score) and ``keypoints`` (x, y, score) in input
    pixels. Persons scoring above ``score_threshold`` are kept and mapped back to the images, as mmpose's
    ``BottomupPoseEstimator`` maps them.

    Every step runs on the device the model runs on, vectorized over the batch. The outputs of all batches are
    concatenated and the kept persons selected with one boolean mask: that selection is the one place the host waits
    for the device, once per call, since the number of kept persons decides the result's size (besides ONNX Runtime
    and Triton returning their outputs after each run). Image sizes enter as Python numbers or through pinned memory.

    The graph's own suppression drops persons below ``nms_score_threshold`` and pads every image's rows with filler
    rows scoring below it, which can be permuted across the images of a batch; ``score_threshold`` must therefore
    not be below it.

    Parameters
    ----------
    graph : GraphRuntime
        Model taking normalized images of shape (B, 3, H, W) as its only input and returning ``dets`` and
        ``keypoints``.
    layout : KeypointLayout
        Keypoint layout of the results: the layout the model predicts, or a restriction of it to body parts, to which
        the keypoints are narrowed on the device. Persons are found, scored and boxed as without a restriction.
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    normalization : PixelNormalization
        Mean, standard deviation and channel order of the inputs.
    score_threshold : float
        Lowest person score kept, exclusive; at least ``nms_score_threshold``.
    nms_score_threshold : float
        Score threshold of the suppression inside the graph, below which its rows are filler; the
        ``RtmoParameters`` of the settings hold it.
    sampler : SamplingLibrary
        Which implementation letterboxes images given to the NumPy API.
    fill_value : float
        Value of the border around letterboxed images.
    max_batch_size : int
        Most images per model call.
    use_assessment : UseAssessment | None
        Assessment of the intended use of the weights, when a use policy was checked.
    boxes_output : str
        Name of the box output.
    keypoints_output : str
        Name of the keypoint output.

    Raises
    ------
    ValueError
        If the graph does not take exactly one input or lacks an output, a size is not positive, or
        ``score_threshold`` is below ``nms_score_threshold``.
    """

    def __init__(
        self,
        *,
        graph: GraphRuntime,
        layout: KeypointLayout,
        input_width: int,
        input_height: int,
        normalization: PixelNormalization,
        score_threshold: float = 0.1,
        nms_score_threshold: float,
        sampler: SamplingLibrary = SamplingLibrary.TORCH,
        fill_value: float = 114.0,
        max_batch_size: int = 8,
        use_assessment: UseAssessment | None = None,
        boxes_output: str = "dets",
        keypoints_output: str = "keypoints",
    ) -> None:
        if len(graph.input_names) != 1:
            raise ValueError(f"one-stage graphs take one input. got {graph.input_names}")
        missing: set[str] = {boxes_output, keypoints_output} - set(graph.output_names)
        if missing:
            raise ValueError(f"the graph lacks the outputs {sorted(missing)}.")
        if input_width <= 0 or input_height <= 0 or max_batch_size <= 0:
            raise ValueError(f"sizes must be positive. got {input_width}x{input_height}, batch {max_batch_size}")
        if score_threshold < nms_score_threshold:
            raise ValueError(
                f"score_threshold {score_threshold} is below the graph's nms_score_threshold {nms_score_threshold}."
            )
        super().__init__(graph, layout, use_assessment)
        self._input_width: int = input_width
        self._input_height: int = input_height
        self._normalization: PixelNormalization = normalization
        self._score_threshold: float = score_threshold
        self._sampler: InputSampler = InputSampler(
            input_width, input_height, InputAlignment.STANDARD, sampler, fill_value
        )
        self._max_batch_size: int = max_batch_size
        self._boxes_output: str = boxes_output
        self._keypoints_output: str = keypoints_output

    def estimate_images(self, images: Sequence[ImageInput]) -> PackedPoseBatch:
        """
        Find the persons of images and estimate their poses.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Images, PIL or image containers, of any sizes.

        Returns
        -------
        PackedPoseBatch
            The kept persons of all images, image after image, with their XYXY boxes and scores.

        Raises
        ------
        ValueError
            If there are no images.
        """
        arrays: list[UInt8Array] = [RgbConversion.to_array(image) for image in images]
        if not arrays:
            raise ValueError("at least one image is needed.")
        sizes: tuple[tuple[int, int], ...] = tuple((int(array.shape[1]), int(array.shape[0])) for array in arrays)
        if self._sampler.is_host_sampled:
            return self._estimate(sizes, ChannelOrder.RGB, host_images=arrays).to_packed()
        return self._estimate(sizes, ChannelOrder.RGB, images=ImageTensors.from_arrays(arrays, self.device)).to_packed()

    def estimate_image_tensors(
        self,
        images: torch.Tensor | Sequence[torch.Tensor],
        channel_order: ChannelOrder = ChannelOrder.RGB,
    ) -> PoseTensors:
        """
        Find the persons of images and estimate their poses, on the device.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor]
            Images of shape (3, H, W) of any sizes, or one tensor (B, 3, H, W), which is letterboxed as one batch
            without being split; on the 0-255 scale, moved to the model's device when elsewhere.
        channel_order : ChannelOrder
            Channel order of the images, ``rgb`` or ``bgr``.

        Returns
        -------
        PoseTensors
            The kept persons of all images, image after image, with their XYXY boxes and scores.

        Raises
        ------
        ValueError
            If there are no images.
        """
        device: torch.device = self.device
        stack: torch.Tensor | list[torch.Tensor]
        sizes: tuple[tuple[int, int], ...]
        if isinstance(images, torch.Tensor):
            stack = HostUpload.move(images, device)
            sizes = tuple((int(stack.shape[3]), int(stack.shape[2])) for _ in range(int(stack.shape[0])))
        else:
            stack = [HostUpload.move(image, device) for image in images]
            sizes = tuple((int(image.shape[2]), int(image.shape[1])) for image in stack)
        if not sizes:
            raise ValueError("at least one image is needed.")
        return self._estimate(sizes, channel_order, images=stack)

    def _estimate(
        self,
        sizes: tuple[tuple[int, int], ...],
        channel_order: ChannelOrder,
        *,
        images: torch.Tensor | list[torch.Tensor] | None = None,
        host_images: list[UInt8Array] | None = None,
    ) -> PoseTensors:
        device: torch.device = self.device
        region_device: torch.device = device if images is not None else self._sampler.region_device(device)
        dtype: torch.dtype = CoordinateDtype.of(region_device)
        is_uniform: bool = isinstance(images, torch.Tensor)
        chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for start in range(0, len(sizes), self._max_batch_size):
            rows: slice = slice(start, start + self._max_batch_size)
            chunk_sizes: tuple[tuple[int, int], ...] = sizes[rows]
            regions: InputRegions = (
                InputRegions.letterbox_uniform(
                    len(chunk_sizes), *chunk_sizes[0], self._input_width, self._input_height, dtype, region_device
                )
                if is_uniform
                else InputRegions.letterbox(
                    HostUpload.tensor([[float(w), float(h)] for w, h in chunk_sizes], dtype, region_device),
                    self._input_width,
                    self._input_height,
                )
            )
            # Host images are indexed in the whole list, device images in the chunk.
            first: int = start if images is None else 0
            indices: torch.Tensor = torch.arange(
                first, first + len(chunk_sizes), dtype=torch.int64, device=region_device
            )
            chunk_images: torch.Tensor | list[torch.Tensor] | None = None if images is None else images[rows]
            pixels: torch.Tensor = self._sampler.sample(
                regions, indices, device, images=chunk_images, host_images=host_images
            )
            outputs: dict[str, torch.Tensor] = self._graph.run_tensors(
                {self._graph.input_names[0]: self._normalization.apply(pixels, channel_order)}
            )
            chunks.append(self._map(regions, outputs[self._boxes_output], outputs[self._keypoints_output]))
        boxes, box_scores, coordinates, scores = self._concatenate(chunks)
        # Boolean indexing sizes its result from the mask, so the host waits here, once per call.
        is_kept: torch.Tensor = box_scores > self._score_threshold
        counts: torch.Tensor = is_kept.sum(dim=1)
        offsets: torch.Tensor = torch.cat((counts.new_zeros(1), torch.cumsum(counts, dim=0)))
        kept_scores: torch.Tensor = scores[is_kept].float()
        return PoseTensors(
            layout=self._layout,
            coordinates=coordinates[is_kept],
            scores=kept_scores,
            is_valid=torch.ones_like(kept_scores, dtype=torch.bool),
            offsets=offsets,
            image_sizes=sizes,
            boxes=boxes[is_kept],
            box_format=Box2DFormat.XYXY,
            person_scores=box_scores[is_kept].float(),
        )

    def _map(
        self, regions: InputRegions, detections: torch.Tensor, keypoints: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        keypoint_count: int = self.model_layout.size
        if detections.ndim != 3 or detections.shape[2] != 5:
            raise ValueError(f"dets must have shape (B, N, 5). got {tuple(detections.shape)}")
        if tuple(keypoints.shape) != (*detections.shape[:2], keypoint_count, 3):
            raise ValueError(f"keypoints must have shape (B, N, {keypoint_count}, 3). got {tuple(keypoints.shape)}")
        device: torch.device = self.device
        dtype: torch.dtype = CoordinateDtype.of(device)
        placed: InputRegions = InputRegions(
            center=HostUpload.move(regions.center, device, dtype),
            scale=HostUpload.move(regions.scale, device, dtype),
        )
        detections = detections.to(device)
        keypoints = self._narrow(keypoints.to(device), 2)
        mapped_keypoints: torch.Tensor = placed.points_to_image(
            keypoints[..., :2].reshape(len(placed), -1, 2), self._input_width, self._input_height
        ).reshape(keypoints.shape[0], -1, self._layout.size, 2)
        mapped_boxes: torch.Tensor = placed.boxes_to_image(detections[..., :4], self._input_width, self._input_height)
        return mapped_boxes, detections[..., 4], mapped_keypoints, keypoints[..., 2]

    @staticmethod
    def _concatenate(
        chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Graphs pad every image to the same number of rows; chunks of graphs that pad otherwise are padded alike, with
        # rows scoring -inf, so that one mask selects the persons of every chunk.
        rows: int = max(int(chunk[1].shape[1]) for chunk in chunks)
        padded: list[tuple[torch.Tensor, ...]] = []
        for boxes, box_scores, coordinates, scores in chunks:
            missing: int = rows - int(box_scores.shape[1])
            padded.append(
                (
                    functional.pad(boxes, (0, 0, 0, missing)),
                    functional.pad(box_scores, (0, missing), value=float("-inf")),
                    functional.pad(coordinates, (0, 0, 0, 0, 0, missing)),
                    functional.pad(scores, (0, 0, 0, missing)),
                )
                if missing
                else (boxes, box_scores, coordinates, scores)
            )
        boxes_all, box_scores_all, coordinates_all, scores_all = (
            torch.cat(parts) for parts in zip(*padded, strict=True)
        )
        return boxes_all, box_scores_all, coordinates_all, scores_all
