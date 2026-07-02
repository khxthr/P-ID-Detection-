import cv2
import numpy as np
import os
import logging

logger = logging.getLogger("shape_filter")

# Get paths to the template files relative to this file
TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
GLOBE_TEMPLATE_PATH = os.path.join(TEMPLATES_DIR, "groundtruth_class_0.png")
BALL_TEMPLATE_PATH = os.path.join(TEMPLATES_DIR, "groundtruth_class_1.png")

_globe_contour = None
_ball_contour = None

def _get_main_contour(img):
    if img is None or img.size == 0:
        return None
    # Resize to standard size (e.g. 50x50) to normalize scale
    if len(img.shape) == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img
    img_resized = cv2.resize(img_gray, (50, 50))
    _, thresh = cv2.threshold(img_resized, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)

def initialize_templates():
    global _globe_contour, _ball_contour
    if _globe_contour is not None and _ball_contour is not None:
        return True
        
    try:
        globe_img = cv2.imread(GLOBE_TEMPLATE_PATH)
        ball_img = cv2.imread(BALL_TEMPLATE_PATH)
        
        _globe_contour = _get_main_contour(globe_img)
        _ball_contour = _get_main_contour(ball_img)
        
        if _globe_contour is None or _ball_contour is None:
            logger.error("Failed to extract contours from templates.")
            return False
            
        logger.info("Successfully loaded and initialized shape templates.")
        return True
    except Exception as e:
        logger.error(f"Error initializing shape templates: {e}")
        return False

def validate_detection_shape(page_image_path, bbox) -> bool:
    """
    Validates if the shape of a detected valve matching bbox coordinates is actually a ball/globe valve
    by comparing its contour against ground truth templates using Hu Moments.
    """
    initialize_templates()
    if _globe_contour is None or _ball_contour is None:
        # Fallback to True if templates cannot be loaded to avoid breaking the pipeline
        return True
        
    try:
        img = cv2.imread(page_image_path)
        if img is None:
            logger.error(f"Failed to load image for shape verification: {page_image_path}")
            return True
            
        x1, y1, x2, y2 = bbox
        padding = 10
        h, w = img.shape[:2]
        crop_x1 = max(0, int(x1) - padding)
        crop_y1 = max(0, int(y1) - padding)
        crop_x2 = min(w, int(x2) + padding)
        crop_y2 = min(h, int(y2) + padding)
        
        crop = img[crop_y1:crop_y2, crop_x1:crop_x2]

        
        c = _get_main_contour(crop)
        if c is None:
            logger.info("No contour extracted from cropped detection area.")
            return False
            
        score_globe = cv2.matchShapes(c, _globe_contour, cv2.CONTOURS_MATCH_I1, 0)
        score_ball = cv2.matchShapes(c, _ball_contour, cv2.CONTOURS_MATCH_I1, 0)
        
        best_score = min(score_globe, score_ball)
        logger.info(f"Shape validation match score: {best_score:.4f} (Globe: {score_globe:.4f}, Ball: {score_ball:.4f}) for bbox {bbox}")
        
        # We use a threshold of 0.8 to filter out non-circular valve styles like standard gate valves (scores > 1.0)
        if best_score > 0.8:
            logger.info(f"Discarding false positive valve detection (match score {best_score:.4f} > 0.8)")
            return False
            
        return True
    except Exception as e:
        logger.error(f"Error validating shape: {e}")
        return True
