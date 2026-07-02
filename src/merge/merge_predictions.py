import logging
from typing import List
from src.detection.detect_tiles import Detection

logger = logging.getLogger(__name__)

def compute_iou(box1: List[float], box2: List[float]) -> float:
    """
    Computes the Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        box1: Coordinates of box 1 [xmin, ymin, xmax, ymax].
        box2: Coordinates of box 2 [xmin, ymin, xmax, ymax].
        
    Returns:
        Intersection area / Union area (float between 0.0 and 1.0).
    """
    # Determine the coordinates of the intersection rectangle
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    # Area of intersection
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h
    
    # Area of individual boxes
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    # Area of union
    union = area1 + area2 - intersection
    
    if union <= 0.0:
        return 0.0
        
    return intersection / union

def merge_predictions(detections: List[Detection], iou_threshold: float = 0.5, num_tiles: int = 0) -> List[Detection]:
    """
    Performs Global Non-Maximum Suppression (NMS) to resolve duplicate detections.
    Duplicates are resolved class-by-class and page-by-page using global page coordinates.
    
    Args:
        detections: List of raw candidate detections from all tiles.
        iou_threshold: Overlap ratio threshold for removing overlapping boxes.
        num_tiles: Total number of tiles processed.
        
    Returns:
        A list of deduplicated high-confidence detections.
    """
    # Group detections by class for initial count logging
    class_counts = {}
    for det in detections:
        class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1

    logger.info("=========================================")
    logger.info("NMS Process Start:")
    logger.info(f"Total number of tiles processed: {num_tiles}")
    logger.info(f"Total raw detections received from YOLO: {len(detections)}")
    for cls_name, count in class_counts.items():
        logger.info(f"  Class '{cls_name}': {count} detections")
    logger.info("=========================================")

    if not detections:
        logger.info("Number of detections remaining: 0")
        logger.info("Number of duplicate detections removed: 0")
        return []
        
    logger.info("=========================================")
    logger.info("Before NMS Detections:")
    for idx, det in enumerate(detections):
        logger.info(
            f"  [{idx+1}] Class: {det.class_name} (ID: {det.class_id}) | "
            f"Conf: {det.confidence:.4f} | "
            f"Box: [{det.global_xmin:.1f}, {det.global_ymin:.1f}, {det.global_xmax:.1f}, {det.global_ymax:.1f}]"
        )
    logger.info("=========================================")
        
    # Group detections by page number (NMS should only compare objects on the same page)
    pages = {}
    for det in detections:
        pages.setdefault(det.page_number, []).append(det)
        
    merged_detections = []
    
    for page_num, page_dets in pages.items():
        # Group page detections by class (NMS is class-specific)
        classes = {}
        for det in page_dets:
            classes.setdefault(det.class_id, []).append(det)
            
        page_merged_count = 0
        for class_id, class_dets in classes.items():
            # Sort detections of this class by confidence score descending
            sorted_dets = sorted(class_dets, key=lambda d: d.confidence, reverse=True)
            keep_dets = []
            
            while sorted_dets:
                # Keep the first detection (highest confidence score)
                best_det = sorted_dets.pop(0)
                keep_dets.append(best_det)
                
                remaining_dets = []
                best_box = [
                    best_det.global_xmin,
                    best_det.global_ymin,
                    best_det.global_xmax,
                    best_det.global_ymax
                ]
                
                # Check intersection with all other detections
                for det in sorted_dets:
                    box = [
                        det.global_xmin,
                        det.global_ymin,
                        det.global_xmax,
                        det.global_ymax
                    ]
                    iou = compute_iou(best_box, box)
                    
                    # Discard if overlap is greater than the NMS threshold
                    if iou < iou_threshold:
                        remaining_dets.append(det)
                        
                sorted_dets = remaining_dets
                
            page_merged_count += len(keep_dets)
            merged_detections.extend(keep_dets)
            
        logger.info(f"Page {page_num}: Merged {len(page_dets)} initial detections down to {page_merged_count} unique objects using NMS (IoU threshold={iou_threshold}).")
        
    # Post-NMS class count and duplicate removal analysis
    post_class_counts = {}
    for det in merged_detections:
        post_class_counts[det.class_name] = post_class_counts.get(det.class_name, 0) + 1
        
    removed_class_counts = {}
    for cls_name, pre_count in class_counts.items():
        post_count = post_class_counts.get(cls_name, 0)
        removed_class_counts[cls_name] = pre_count - post_count

    logger.info("=========================================")
    logger.info("NMS Process End:")
    logger.info(f"Number of detections remaining: {len(merged_detections)}")
    logger.info(f"Number of duplicate detections removed: {len(detections) - len(merged_detections)}")
    for cls_name, removed_count in removed_class_counts.items():
        logger.info(f"  Class '{cls_name}': {removed_count} duplicate detections removed")
    logger.info("=========================================")

    logger.info("=========================================")
    logger.info("After NMS Detections (Passed to Annotation):")
    for idx, det in enumerate(merged_detections):
        logger.info(
            f"  [{idx+1}] Class: {det.class_name} (ID: {det.class_id}) | "
            f"Conf: {det.confidence:.4f} | "
            f"Box: [{det.global_xmin:.1f}, {det.global_ymin:.1f}, {det.global_xmax:.1f}, {det.global_ymax:.1f}]"
        )
    logger.info("=========================================")
    return merged_detections
