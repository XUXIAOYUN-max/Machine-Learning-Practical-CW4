from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import label

class_labels_dict = {
    "Sky": 0,
    "Building": 1,
    "Pole": 2,
    "Road": 3,
    "LaneMarking": 4,
    "SideWalk": 5,
    "Pavement": 6,
    "Tree": 7,
    "SignSymbol": 8,
    "Fence": 9,
    "Car_Bus": 10,
    "Pedestrian": 11,
    "Bicyclist": 12,
    "Unlabelled": 13,
}

Coordinates = Tuple[np.ndarray, np.ndarray]
PixelSet = Set[Tuple[int, int]]
LabeledObject = Tuple[PixelSet, str]


def _validate_inputs(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    class_label: str,
    iou_threshold: float,
    size_percentile: float,
) -> None:
    if len(gt_masks) != len(pred_masks):
        raise ValueError(
            "gt_masks and pred_masks must contain the same number of frames. "
            f"Got {len(gt_masks)} and {len(pred_masks)}."
        )

    for idx, (gt_frame, pred_frame) in enumerate(zip(gt_masks, pred_masks)):
        if gt_frame.shape != pred_frame.shape:
            raise ValueError(
                "Each gt/pred frame pair must have the same shape. "
                f"Mismatch at index {idx}: {gt_frame.shape} vs {pred_frame.shape}."
            )

    if class_label not in class_labels_dict:
        valid_labels = ", ".join(class_labels_dict.keys())
        raise ValueError(
            f"Unknown class_label '{class_label}'. Valid labels: {valid_labels}."
        )

    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(
            f"iou_threshold must be in [0, 1]. Got {iou_threshold}."
        )

    if not (0.0 <= size_percentile <= 100.0):
        raise ValueError(
            f"size_percentile must be in [0, 100]. Got {size_percentile}."
        )


def _extract_connected_components(binary_mask: np.ndarray) -> List[Coordinates]:
    labeled, num_objs = label(binary_mask)
    objects: List[Coordinates] = []
    for obj_id in range(1, num_objs + 1):
        objects.append(np.where(labeled == obj_id))
    return objects


def _collect_frame_objects(
    gt_frame: np.ndarray, pred_frame: np.ndarray, class_idx: int
) -> Dict[str, List[Coordinates]]:
    gt_binary = (gt_frame == class_idx).astype(np.uint8)
    pred_binary = (pred_frame == class_idx).astype(np.uint8)

    return {
        "gt_objects": _extract_connected_components(gt_binary),
        "pred_objects": _extract_connected_components(pred_binary),
    }


def _area(coords: Coordinates) -> int:
    return len(coords[0])


def _size_category(area: int, threshold: float) -> str:
    return "small" if area < threshold else "large"


def _coords_to_pixel_set(coords: Coordinates) -> PixelSet:
    return set(zip(coords[0], coords[1]))


def _label_objects_by_size(
    objects: Sequence[Coordinates], threshold: float
) -> List[LabeledObject]:
    labeled: List[LabeledObject] = []
    for coords in objects:
        obj_area = _area(coords)
        labeled.append((_coords_to_pixel_set(coords), _size_category(obj_area, threshold)))
    return labeled


def _iou(pixels_a: PixelSet, pixels_b: PixelSet) -> float:
    intersection = len(pixels_a.intersection(pixels_b))
    union = len(pixels_a.union(pixels_b))
    return intersection / union if union > 0 else 0.0


def _safe_precision(tp: int, fp: int) -> float:
    return tp / (tp + fp + 1e-10)


def _safe_recall(tp: int, fn: int) -> float:
    return tp / (tp + fn + 1e-10)


def _safe_f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall + 1e-10)


def _print_summary(
    class_label: str,
    dynamic_threshold: float,
    total_small_gt: int,
    total_large_gt: int,
    total_small_pred: int,
    total_large_pred: int,
    precision_small: float,
    precision_large: float,
    recall_small: float,
    recall_large: float,
    f1_small: float,
    f1_large: float,
    fp_small: int,
    fp_large: int,
    fn_small: int,
    fn_large: int,
    tp_small: int,
    tp_large: int,
) -> None:
    print(f"\n{'Metric':<30}{'Small Objects':<20}{'Large Objects':<20}")
    print("=" * 70)
    print(f"{'Class Name':<30}{class_label:<20}")
    print(f"{'Size Threshold (pixels)':<30}{dynamic_threshold:<20.2f}")
    print("=" * 70)
    print(f"{'Total Ground Truths':<30}{total_small_gt:<20}{total_large_gt:<20}")
    print(f"{'Total Predicted':<30}{total_small_pred:<20}{total_large_pred:<20}")
    print(f"{'Precision':<30}{precision_small:<20.4f}{precision_large:<20.4f}")
    print(f"{'Recall':<30}{recall_small:<20.4f}{recall_large:<20.4f}")
    print(f"{'F1 Score':<30}{f1_small:<20.4f}{f1_large:<20.4f}")
    print(f"{'False Positives (FP)':<30}{fp_small:<20}{fp_large:<20}")
    print(f"{'False Negatives (FN)':<30}{fn_small:<20}{fn_large:<20}")
    print(f"{'True Positives (TP)':<30}{tp_small:<20}{tp_large:<20}")
    print("=" * 70)


def compute_object_level_stats_percentile(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    class_label: str,  # "Pedestrian"
    iou_threshold: float = 0.25,
    size_percentile: float = 50.0,
    verbose: bool = True,
):
    """
    Computes object-level metrics (precision, recall, F1) *separately* for
    'small' vs. 'large' objects of a single class (class_label), where the
    boundary between small & large is determined by the user-specified
    percentile (size_percentile) of GT object areas.

    1) First pass: gather ALL ground-truth object areas across the dataset
       for 'class_label' and find the area threshold = np.percentile(...).
    2) Second pass: do IoU-based matching (GT vs. predicted objects).
       - If an object's area < threshold => "small"
       - If an object's area >= threshold => "large"

    Returns:
      p_small, r_small, f1_small, p_large, r_large, f1_large
    """
    _validate_inputs(
        gt_masks=gt_masks,
        pred_masks=pred_masks,
        class_label=class_label,
        iou_threshold=iou_threshold,
        size_percentile=size_percentile,
    )

    class_idx = class_labels_dict[class_label]

    all_gt_areas: List[int] = []
    frame_data: List[Dict[str, List[Coordinates]]] = []

    n_frames = len(gt_masks)
    for i in range(n_frames):
        frame_objects = _collect_frame_objects(gt_masks[i], pred_masks[i], class_idx)
        frame_data.append(frame_objects)
        all_gt_areas.extend(_area(coords) for coords in frame_objects["gt_objects"])

    if len(all_gt_areas) == 0:
        return 0, 0, 0, 0, 0, 0

    dynamic_threshold = np.percentile(all_gt_areas, size_percentile)

    tp_small = fp_small = fn_small = 0
    tp_large = fp_large = fn_large = 0
    total_small_gt = total_large_gt = 0
    total_small_pred = total_large_pred = 0

    for i in range(n_frames):
        gt_objects = frame_data[i]["gt_objects"]
        pred_objects = frame_data[i]["pred_objects"]

        labeled_gt_objs = _label_objects_by_size(gt_objects, dynamic_threshold)
        labeled_pred_objs = _label_objects_by_size(pred_objects, dynamic_threshold)

        matched_gt = set()
        matched_pred = set()

        for gt_idx, (gt_pixels, gt_size_cat) in enumerate(labeled_gt_objs):
            best_iou = 0.0
            best_pred_idx = None

            for pred_idx, (pred_pixels, _) in enumerate(labeled_pred_objs):
                if pred_idx in matched_pred:
                    continue
                candidate_iou = _iou(gt_pixels, pred_pixels)
                if candidate_iou > best_iou:
                    best_iou = candidate_iou
                    best_pred_idx = pred_idx

            if best_iou >= iou_threshold and best_pred_idx is not None:
                if gt_size_cat == "small":
                    tp_small += 1
                else:
                    tp_large += 1
                matched_gt.add(gt_idx)
                matched_pred.add(best_pred_idx)

        for gt_idx, (_, gt_size_cat) in enumerate(labeled_gt_objs):
            if gt_idx not in matched_gt:
                if gt_size_cat == "small":
                    fn_small += 1
                else:
                    fn_large += 1

        for pred_idx, (_, pred_size_cat) in enumerate(labeled_pred_objs):
            if pred_idx not in matched_pred:
                if pred_size_cat == "small":
                    fp_small += 1
                else:
                    fp_large += 1

        for _, size_cat in labeled_gt_objs:
            if size_cat == "small":
                total_small_gt += 1
            else:
                total_large_gt += 1

        for _, size_cat in labeled_pred_objs:
            if size_cat == "small":
                total_small_pred += 1
            else:
                total_large_pred += 1

    precision_small = _safe_precision(tp_small, fp_small)
    recall_small = _safe_recall(tp_small, fn_small)
    f1_small = _safe_f1(precision_small, recall_small)

    precision_large = _safe_precision(tp_large, fp_large)
    recall_large = _safe_recall(tp_large, fn_large)
    f1_large = _safe_f1(precision_large, recall_large)

    if verbose:
        _print_summary(
            class_label=class_label,
            dynamic_threshold=dynamic_threshold,
            total_small_gt=total_small_gt,
            total_large_gt=total_large_gt,
            total_small_pred=total_small_pred,
            total_large_pred=total_large_pred,
            precision_small=precision_small,
            precision_large=precision_large,
            recall_small=recall_small,
            recall_large=recall_large,
            f1_small=f1_small,
            f1_large=f1_large,
            fp_small=fp_small,
            fp_large=fp_large,
            fn_small=fn_small,
            fn_large=fn_large,
            tp_small=tp_small,
            tp_large=tp_large,
        )

    return precision_small, recall_small, f1_small, precision_large, recall_large, f1_large
