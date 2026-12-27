from __future__ import annotations

from collections.abc import Sequence

import torch
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ImageBatch, ImageInput
from inference_engine import GraphRuntime, TensorRowGroups, WidestFloat
from license_kit import UseAssessment

from .....coordinates import ImageCoordinateSpace
from .....input_sampling import (
    InputAlignment,
    InputRegions,
    InputSampler,
    LoadedImages,
    PixelNormalization,
    SamplingLibrary,
)
from .....keypoints import KeypointLayout
from .....result import PoseBatch
from .....result.tensor import PoseTensors
from .....runtime import PoseModel
from .output import RtmoOutput


class RtmoPoseEstimator(PoseModel):
    """
    Runs RTMO, which finds every person of whole images together with their keypoints in one model call.

    Each image is scaled to fit the input and centered on a border of ``fill_value``, mmpose's ``BottomupResize``
    (``resize_mode='fit'``, non-UDP warp); the graph returns at most ``N`` persons per image after its own
    non-maximum suppression, as boxes ``dets`` (x1, y1, x2, y2, score) and ``keypoints`` (x, y, score) in input
    pixels. Persons scoring above ``score_threshold`` are kept and mapped back to the images, as mmpose's
    ``BottomupPoseEstimator`` maps them. The result holds the box, the score and the keypoints of a person in the same
    row, so it is the detection and the pose of an image at once.

    Every step runs on the device the model runs on, vectorized over the batch. The outputs of all batches are
    concatenated and the rows of the kept persons found once: that is the one place the host waits for the device, once
    per call, since the number of kept persons decides the result's size (besides ONNX Runtime and Triton returning
    their outputs after each run).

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
    ) -> None:
        if len(graph.input_names) != 1:
            raise ValueError(f"one-stage graphs take one input. got {graph.input_names}")
        missing: set[str] = {output.value for output in RtmoOutput} - set(graph.output_names)
        if missing:
            raise ValueError(f"the graph lacks the outputs {sorted(missing)}.")
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive. got {max_batch_size}")
        if score_threshold < nms_score_threshold:
            raise ValueError(
                f"score_threshold {score_threshold} is below the graph's nms_score_threshold {nms_score_threshold}."
            )
        super().__init__(graph, layout, use_assessment)
        self._score_threshold: float = score_threshold
        self._sampler: InputSampler = InputSampler(
            input_width, input_height, normalization, InputAlignment.STANDARD, sampler, fill_value
        )
        self._max_batch_size: int = max_batch_size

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
            If there are no images.
        """
        return self._estimate(self._sampler.load(images, self.device)).to_batch()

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

    def _estimate(self, images: LoadedImages) -> PoseTensors:
        if len(images) == 0:
            raise ValueError("at least one image is needed.")
        device: torch.device = self.device
        width, height = self._sampler.input_width, self._sampler.input_height
        sizes: torch.Tensor = InputSampler.region_sizes(images)
        regions: InputRegions = InputRegions.letterbox(sizes.to(WidestFloat.of(sizes.device)), width, height)
        chunks: list[tuple[torch.Tensor, ...]] = []
        for start in range(0, len(images), self._max_batch_size):
            rows: slice = slice(start, start + self._max_batch_size)
            chunk: InputRegions = regions[rows]
            own_images: torch.Tensor = torch.arange(len(chunk), dtype=torch.int64, device=sizes.device)
            inputs: torch.Tensor = self._sampler.sample(images[rows], chunk, own_images, device)
            outputs: dict[str, torch.Tensor] = self._graph.run_tensors({self._graph.input_names[0]: inputs})
            chunks.append(
                self._persons(
                    chunk.to(device), start, outputs[RtmoOutput.DETS.value], outputs[RtmoOutput.KEYPOINTS.value]
                )
            )
        boxes, person_scores, coordinates, scores, image_indices = (
            torch.cat(parts) for parts in zip(*chunks, strict=True)
        )
        # The host waits here, once per call, for the number of persons.
        kept: torch.Tensor = (person_scores > self._score_threshold).nonzero().squeeze(1)
        kept_scores: torch.Tensor = scores[kept].float()
        return PoseTensors(
            layout=self._layout,
            coordinates=coordinates[kept],
            scores=kept_scores,
            is_valid=torch.ones_like(kept_scores, dtype=torch.bool),
            row_groups=TensorRowGroups.from_group_indices(image_indices[kept], len(images)),
            spaces=ImageCoordinateSpace.of_sizes(InputSampler.host_sizes(images)),
            boxes=Boxes2D(boxes[kept], Box2DFormat.XYXY),
            person_scores=person_scores[kept].float(),
        )

    def _persons(
        self, regions: InputRegions, first_image: int, detections: torch.Tensor, keypoints: torch.Tensor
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
        width, height = self._sampler.input_width, self._sampler.input_height
        detections = detections.to(self.device)
        keypoints = self._narrow(keypoints.to(self.device), 2)
        boxes: torch.Tensor = regions.boxes_to_image(detections[..., :4], width, height)
        coordinates: torch.Tensor = regions.points_to_image(keypoints[..., :2].flatten(1, 2), width, height)
        image_indices: torch.Tensor = torch.arange(first_image, first_image + images, device=self.device)
        return (
            boxes.reshape(-1, 4),
            detections[..., 4].reshape(-1),
            coordinates.reshape(-1, self._layout.size, 2),
            keypoints[..., 2].flatten(0, 1),
            image_indices.repeat_interleave(persons),
        )
