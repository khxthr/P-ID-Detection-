import os
import time
import sys
import logging
from pathlib import Path
# pyrefly: ignore [missing-import]
import fitz  # PyMuPDF
# pyrefly: ignore [missing-import]
from ultralytics import YOLO

# Set up simple logging to stdout
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("test_pipeline")

# Add the workspace root to python path to ensure imports resolve
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import settings
from src.pdf.pdf_to_image import pdf_to_images
from src.tiling.split_image import split_page_image
from src.detection.detect_tiles import detect_tiles
from src.merge.merge_predictions import merge_predictions
from src.draw.draw_boxes import draw_boxes_on_image
from src.ocr.ocr_pipeline import run_ocr_pipeline

def create_test_pdf(png_path: str, pdf_out_path: str) -> None:
    """Helper to convert a PNG image into a valid PDF document for end-to-end testing."""
    logger.info(f"Creating test PDF from PNG: {png_path} -> {pdf_out_path}")
    
    doc = fitz.open()
    img_doc = fitz.open(png_path)
    
    # Get image dimensions and convert to PDF bytes
    rect = img_doc[0].rect
    pdf_bytes = img_doc.convert_to_pdf()
    img_doc.close()
    
    # Insert image page
    single_page_pdf = fitz.open("pdf", pdf_bytes)
    page = doc.new_page(width=rect.width, height=rect.height)
    page.show_pdf_page(rect, single_page_pdf, 0)
    
    # Save PDF
    doc.save(pdf_out_path)
    doc.close()
    logger.info("Test PDF successfully created.")

def run_integration_test():
    """Executes the full P&ID analysis pipeline programmatically and asserts correct outputs."""
    logger.info("Starting End-to-End P&ID Analysis Pipeline Test...")
    
    # 1. Setup paths
    png_source = "test_images/image copy 2.png"
    pdf_test_path = "test_images/test_drawing.pdf"
    
    # Ensure source PNG exists
    if not os.path.exists(png_source):
        logger.error(f"Test source image missing at {png_source}. Cannot run test.")
        return False
        
    # Create the test PDF
    create_test_pdf(png_source, pdf_test_path)
    
    # Ensure settings directories exist
    settings.ensure_directories()
    
    # Define request subfolders
    test_id = "test_run"
    req_upload_dir = settings.UPLOAD_DIR / test_id
    req_tile_dir = settings.TILE_DIR / test_id
    
    req_upload_dir.mkdir(parents=True, exist_ok=True)
    req_tile_dir.mkdir(parents=True, exist_ok=True)
    
    t_start = time.perf_counter()
    
    # Step 1: Convert PDF to High Resolution Image
    logger.info("Step 1: Running PDF-to-Image Conversion...")
    pages = pdf_to_images(
        pdf_path=pdf_test_path,
        output_dir=str(req_upload_dir),
        dpi=settings.DPI
    )
    
    assert len(pages) == 1, "PDF should contain exactly 1 page."
    page_meta = pages[0]
    logger.info(f"Page converted successfully. Image size: {page_meta['width']}x{page_meta['height']} px")
    
    # Step 2: Split Image into Overlapping Tiles
    logger.info("Step 2: Splitting page image into overlapping 1024x1024 tiles...")
    tiles = split_page_image(
        image_path=page_meta["image_path"],
        page_number=page_meta["page_number"],
        output_dir=str(req_tile_dir),
        tile_size=settings.TILE_SIZE,
        overlap_pct=settings.OVERLAP_PCT
    )
    
    assert len(tiles) > 0, "Tiling should generate at least one tile."
    logger.info(f"Generated {len(tiles)} overlapping tiles successfully.")
    
    # Step 3: Run YOLO Inference (Pre-load weights)
    logger.info("Step 3: Loading YOLO model once...")
    assert settings.WEIGHTS_PATH.exists(), f"YOLO weights file {settings.WEIGHTS_PATH} must exist."
    
    model = YOLO(str(settings.WEIGHTS_PATH))
    model.to(settings.DEVICE)
    
    logger.info("Step 4: Executing YOLO inference on all tiles...")
    raw_detections = detect_tiles(
        tiles=tiles,
        model=model,
        conf_threshold=settings.CONF_THRESHOLD,
        batch_size=settings.BATCH_SIZE
    )
    logger.info(f"Inference complete. Found {len(raw_detections)} candidate detections.")
    
    # Step 5: Global NMS Merge
    logger.info("Step 5: Merging predictions via Global class-specific NMS...")
    merged_detections = merge_predictions(
        detections=raw_detections,
        iou_threshold=settings.IOU_THRESHOLD
    )
    logger.info(f"NMS complete. Kept {len(merged_detections)} unique detections.")
    
    # Step 5b: Run OCR Hook
    logger.info("Step 5b: Testing OCR pipeline placeholder...")
    ocr_results = run_ocr_pipeline([page_meta], merged_detections)
    assert isinstance(ocr_results, list), "OCR pipeline must return a list."
    
    # Step 6: Draw Bounding Boxes on Original image
    logger.info("Step 6: Annotating original drawing image...")
    annotated_filename = f"test_annotated_page_1.png"
    annotated_path = settings.RESULTS_DIR / annotated_filename
    
    saved_path = draw_boxes_on_image(
        image_path=page_meta["image_path"],
        detections=merged_detections,
        output_path=str(annotated_path)
    )
    
    assert os.path.exists(saved_path), "Annotated image must be saved."
    logger.info(f"Annotated drawing saved to: {saved_path}")
    
    t_total = time.perf_counter() - t_start
    logger.info(f"Pipeline Test PASSED in {t_total:.3f} seconds!")
    
    # Print out results for review
    logger.info("\nDetections summary:")
    for idx, det in enumerate(merged_detections):
         logger.info(f"  {idx+1}. Class: {det.class_name} | Conf: {det.confidence:.4f} | Box: [{det.global_xmin:.1f}, {det.global_ymin:.1f}, {det.global_xmax:.1f}, {det.global_ymax:.1f}]")
         
    return True

if __name__ == "__main__":
    success = run_integration_test()
    sys.exit(0 if success else 1)
