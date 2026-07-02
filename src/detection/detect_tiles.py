import logging
from dataclasses import dataclass
from typing import List
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from src.tiling.split_image import TileMetadata
from src.config.settings import settings
from src.services.inference_service import inference_service

logger = logging.getLogger(__name__)

@dataclass
class Detection:
    """Dataclass holding details of a single symbol detection."""
    class_id: int
    class_name: str
    confidence: float
    
    # Tile-relative coordinates
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    
    # Metadata context
    page_number: int
    tile_id: str
    offset_x: int
    offset_y: int
    
    # Global image coordinates
    global_xmin: float
    global_ymin: float
    global_xmax: float
    global_ymax: float

def detect_tiles(
    tiles: List[TileMetadata],
    model: YOLO = None,
    conf_threshold: float = 0.25,
    batch_size: int = 16
) -> List[Detection]:
    """
    Runs YOLO inference on a list of tile images in batches and translates coordinates.
    
    Args:
        tiles: List of TileMetadata objects.
        model: Unused parameter kept for backward compatibility (delegated to InferenceService).
        conf_threshold: Confidence threshold for predictions.
        batch_size: Number of tiles to pass to YOLO in a single forward pass.
        
    Returns:
        A list of Detection objects mapped back to the original full-size image space.
    """
    if not tiles:
        logger.warning("No tiles provided for inference.")
        return []
        
    detections = []
    active_model = model or inference_service.get_model()
    
    # Run YOLO in batches to maximize CPU/GPU hardware utilization
    for i in range(0, len(tiles), batch_size):
        batch_tiles = tiles[i:i + batch_size]
        tile_paths = [t.tile_image_path for t in batch_tiles]
        
        logger.info(f"Running inference on batch {i // batch_size + 1}/{(len(tiles) - 1) // batch_size + 1} ({len(tile_paths)} tiles)...")
        
        try:
            results = inference_service.predict(
                source=tile_paths,
                conf=conf_threshold,
                imgsz=settings.YOLO_IMGSZ
            )
        except Exception as e:
            logger.error(f"YOLO inference failed on batch starting at index {i}: {e}")
            raise RuntimeError(f"YOLO model inference error: {e}")
            
        for tile_meta, res in zip(batch_tiles, results):
            boxes = res.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                cls_id = int(box.cls.item())
                # Retrieve class name directly from YOLO model names map
                cls_name = active_model.names.get(cls_id, f"Class_{cls_id}")
                conf = float(box.conf.item())
                
                # Check class-specific confidence threshold filter
                target_threshold = settings.CLASS_THRESHOLDS.get(cls_id, conf_threshold)
                logger.info(f"  [RAW YOLO] Tile: {tile_meta.tile_id} | Class: {cls_name} | Conf: {conf:.4f} (Threshold: {target_threshold:.4f})")
                if conf < target_threshold:
                    continue
                
                # Bounding box in local tile coordinates: [xmin, ymin, xmax, ymax]
                xyxy = box.xyxy[0].tolist()
                xmin, ymin, xmax, ymax = xyxy
                
                # Step 4: Map tile coordinates to global page coordinates
                global_xmin = xmin + tile_meta.offset_x
                global_ymin = ymin + tile_meta.offset_y
                global_xmax = xmax + tile_meta.offset_x
                global_ymax = ymax + tile_meta.offset_y
                
                det = Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    xmin=xmin,
                    ymin=ymin,
                    xmax=xmax,
                    ymax=ymax,
                    page_number=tile_meta.page_number,
                    tile_id=tile_meta.tile_id,
                    offset_x=tile_meta.offset_x,
                    offset_y=tile_meta.offset_y,
                    global_xmin=global_xmin,
                    global_ymin=global_ymin,
                    global_xmax=global_xmax,
                    global_ymax=global_ymax
                )
                detections.append(det)
                
    logger.info(f"YOLO inference complete. Detected {len(detections)} candidate items across {len(tiles)} tiles.")
    
    # Temporary debug logging immediately after inference as requested
    print("YOLO model names:", active_model.names)
    for det in detections:
        print(
            det.class_id,
            active_model.names[det.class_id],
            det.confidence
        )
        
    return detections
