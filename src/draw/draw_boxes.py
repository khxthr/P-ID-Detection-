import os
# pyrefly: ignore [missing-import]
import cv2
import logging
from typing import List, Dict, Tuple
from src.detection.detect_tiles import Detection

logger = logging.getLogger(__name__)

# Distinct BGR colors for standard P&ID classes
# If standard classes differ in case/underscores, we normalize class names during lookup.
COLOR_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "ball_valve": (255, 128, 0),     # Vivid Blue BGR
    "globe_valve": (0, 165, 80),     # Deep Green BGR
    "reducer": (200, 0, 200),        # Violet/Magenta BGR
}

DEFAULT_COLOR = (0, 0, 255)          # Red fallback color

def get_class_color(class_name: str) -> Tuple[int, int, int]:
    """Normalizes the class name and returns its assigned color from the palette."""
    normalized = class_name.lower().replace("_", "").replace(" ", "")
    return COLOR_PALETTE.get(normalized, DEFAULT_COLOR)

def draw_boxes_on_image(
    image_path: str,
    detections: List[Detection],
    output_path: str
) -> str:
    """
    Draws bounding boxes and class labels with confidences on the original drawing image.
    Uses dynamic sizing to ensure annotations scale nicely on high-resolution P&ID files.
    
    Args:
        image_path: Path to the original full-resolution page image.
        detections: List of deduplicated detections for this specific page.
        output_path: Destination path where the annotated image will be saved.
        
    Returns:
        The path to the saved annotated image.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Original image file not found: {image_path}")
        
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to decode original image: {image_path}")
        
    img_h, img_w = image.shape[:2]
    
    # Calculate scale factor relative to the drawing's diagonal length
    diagonal = (img_h ** 2 + img_w ** 2) ** 0.5
    line_thickness = max(2, int(diagonal / 1800))
    font_scale = max(0.4, diagonal / 3600)
    font_thickness = max(1, int(line_thickness / 2.5))
    
    logger.info(f"Drawing {len(detections)} boxes on {img_w}x{img_h} image (thickness={line_thickness}, scale={font_scale:.2f})")
    
    for det in detections:
        # Get bounding box coordinates in global space
        xmin = int(round(det.global_xmin))
        ymin = int(round(det.global_ymin))
        xmax = int(round(det.global_xmax))
        ymax = int(round(det.global_ymax))
        
        # Ensure boxes remain within the drawing boundaries
        xmin = max(0, min(xmin, img_w))
        ymin = max(0, min(ymin, img_h))
        xmax = max(0, min(xmax, img_w))
        ymax = max(0, min(ymax, img_h))
        
        # Select class-specific color
        color = get_class_color(det.class_name)
        
        # Draw bounding box rectangle
        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, line_thickness)
        logger.info(f"  [RENDERED] Class: {det.class_name} | Conf: {det.confidence:.2f} | Box: [{xmin}, {ymin}, {xmax}, {ymax}]")
        
        # Construct label text
        label = f"{det.class_name} {det.confidence:.2f}"
        
        # Calculate size of text for box label background
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        
        # Determine top-left y coordinate for the label box to avoid rendering outside the screen
        text_y_top = max(ymin, text_h + 10)
        
        # Render text outline in black for high contrast readability
        outline_thickness = font_thickness + max(2, int(line_thickness / 2))
        cv2.putText(
            image,
            label,
            (xmin + 2, text_y_top - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),  # Black outline
            outline_thickness,
            lineType=cv2.LINE_AA
        )
        
        # Render text in class-specific color on top
        cv2.putText(
            image,
            label,
            (xmin + 2, text_y_top - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,  # Class-specific color
            font_thickness,
            lineType=cv2.LINE_AA
        )
        
    # Save the annotated drawing
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    success = cv2.imwrite(output_path, image)
    if not success:
        raise Exception(f"Failed to write annotated image to: {output_path}")
        
    logger.info(f"Annotated page image successfully saved to {output_path}")
    return output_path
