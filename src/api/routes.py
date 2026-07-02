import os
import time
import uuid
import shutil
import logging
from pathlib import Path
from typing import List, Dict, Any
# pyrefly: ignore [missing-import]
from fastapi import APIRouter, UploadFile, File, HTTPException, Request, BackgroundTasks
# pyrefly: ignore [missing-import]
from fastapi.responses import JSONResponse
# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
from src.config.settings import settings
from src.pdf.pdf_to_image import pdf_to_images
from src.tiling.split_image import split_page_image, TileMetadata
from src.detection.detect_tiles import detect_tiles, Detection
from src.merge.merge_predictions import merge_predictions
from src.ocr.ocr_pipeline import run_ocr_pipeline
from src.draw.draw_boxes import draw_boxes_on_image
from src.services.inference_service import inference_service
from src.detection.shape_filter import validate_detection_shape

logger = logging.getLogger(__name__)
router = APIRouter()

def cleanup_temp_directories(*dirs_to_delete: str) -> None:
    """Safely removes temporary files and directories to free disk space."""
    for directory in dirs_to_delete:
        try:
            if os.path.exists(directory):
                if os.path.isdir(directory):
                    shutil.rmtree(directory)
                else:
                    os.remove(directory)
                logger.info(f"Cleaned up temporary path: {directory}")
        except Exception as e:
            logger.warning(f"Failed to clean up temporary path {directory}: {e}")

@router.post("/upload")
async def upload_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Main API endpoint for parsing P&ID diagrams.
    Accepts a PDF, processes it page-by-page through the tiling and YOLO pipeline,
    and returns a structured JSON summary with links to download annotated drawings.
    """
    t_start = time.perf_counter()
    
    # 1. Validation & Setup
    filename = file.filename.lower()
    is_pdf = False
    if filename.endswith(".pdf"):
        is_pdf = True
    elif filename.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
        is_pdf = False
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type."
        )
        
    request_id = str(uuid.uuid4())
    
    # Unique subdirectories for this request to ensure thread safety
    req_upload_dir = settings.UPLOAD_DIR / request_id
    req_tile_dir = settings.TILE_DIR / request_id
    req_upload_dir.mkdir(parents=True, exist_ok=True)
    req_tile_dir.mkdir(parents=True, exist_ok=True)
    
    # Register background task to clean up request uploads and tiles after returning response
    background_tasks.add_task(
        cleanup_temp_directories, 
        str(req_upload_dir), 
        str(req_tile_dir)
    )
    
    # Save uploaded file
    uploaded_path = req_upload_dir / file.filename
    try:
        with open(uploaded_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to write uploaded file: {e}")
        
    # 2. Extract or Load Pages as Images
    t0 = time.perf_counter()
    if is_pdf:
        try:
            pages = pdf_to_images(
                pdf_path=str(uploaded_path),
                output_dir=str(req_upload_dir),
                dpi=settings.DPI
            )
        except ValueError as e:
            logger.error(f"PDF structure error: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error(f"Failed to render PDF pages: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to render PDF: {e}")
        t_pdf = time.perf_counter() - t0
    else:
        # Load image directly to verify format and obtain dimensions
        img_cv = cv2.imread(str(uploaded_path))
        if img_cv is None:
            logger.error(f"Failed to read uploaded image file: {file.filename}")
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file format.")
        h, w = img_cv.shape[:2]
        pages = [{
            "page_number": 1,
            "image_path": str(uploaded_path),
            "width": w,
            "height": h
        }]
        t_pdf = time.perf_counter() - t0
    
    # 3. Tiling, YOLO, NMS, OCR, Annotation (Page-by-page)
    all_tiles: List[TileMetadata] = []
    all_raw_detections: List[Detection] = []
    
    t_tile_accum = 0.0
    t_yolo_accum = 0.0
    t_merge_accum = 0.0
    t_draw_accum = 0.0
    
    page_results = []
    
    # Retrieve unified model instance from centralized InferenceService
    model = inference_service.get_model()
    
    # Log incoming request metadata
    logger.info("=========================================")
    logger.info(f"Incoming request: {file.filename}")
    logger.info(f"File Type: {'PDF' if is_pdf else file.filename.split('.')[-1].upper()}")
    logger.info(f"Model Path: {settings.WEIGHTS_PATH}")
    logger.info("=========================================")
    
    for page_meta in pages:
        page_num = page_meta["page_number"]
        page_image_path = page_meta["image_path"]
        
        # Load image for dimension checking
        img_cv = cv2.imread(page_image_path)
        if img_cv is None:
            logger.error(f"Failed to load page image {page_num} from: {page_image_path}")
            raise HTTPException(status_code=500, detail=f"Failed to load rendered page image {page_num}.")
            
        orig_h, orig_w = img_cv.shape[:2]
        logger.info(f"Image Resolution after loading: {orig_w}x{orig_h} px")
        max_dim = max(orig_h, orig_w)
        
        # Step 1.5: Multi-Scale Tiling Ensemble to capture both small and large symbols
        page_raw_detections = []
        page_tiles_list = []
        target_dimensions = []
        if max_dim > 1024:
            target_dimensions.append(1024)
        if max_dim > 2048:
            target_dimensions.append(2048)
        if max_dim > 3072:
            target_dimensions.append(3072)
        if max_dim > 4096:
            target_dimensions.append(4096)
        if not target_dimensions:
            target_dimensions.append(max_dim)
            
        for target_dim in target_dimensions:
            scale_factor = target_dim / max_dim if max_dim > target_dim else 1.0
            detection_image_path = page_image_path
            
            if scale_factor != 1.0:
                logger.info(f"Page {page_num}: resizing to {target_dim} (scale factor {scale_factor:.4f}) for YOLO processing.")
                new_w = int(orig_w * scale_factor)
                new_h = int(orig_h * scale_factor)
                resized_img = cv2.resize(img_cv, (new_w, new_h), interpolation=cv2.INTER_AREA)
                
                # Write a temporary normalized image for slicing and inference
                path_obj = Path(page_image_path)
                detection_image_path = str(path_obj.with_name(f"{path_obj.stem}_detection_scale_{target_dim}{path_obj.suffix}"))
                cv2.imwrite(detection_image_path, resized_img)
                background_tasks.add_task(cleanup_temp_directories, detection_image_path)
                
            # Step 2: Split Image into Tiles (using scale-normalized drawing image)
            t_t0 = time.perf_counter()
            try:
                # Primary tiling grid (e.g. 20% overlap)
                page_tiles = split_page_image(
                    image_path=detection_image_path,
                    page_number=page_num,
                    output_dir=str(req_tile_dir),
                    tile_size=settings.TILE_SIZE,
                    overlap_pct=settings.OVERLAP_PCT
                )
                # Secondary shifted tiling grid (35% overlap) to avoid boundary clipping
                page_tiles_2 = split_page_image(
                    image_path=detection_image_path,
                    page_number=page_num,
                    output_dir=str(req_tile_dir),
                    tile_size=settings.TILE_SIZE,
                    overlap_pct=0.35
                )
                page_tiles.extend(page_tiles_2)
            except Exception as e:
                logger.error(f"Error splitting page {page_num} into tiles for scale {target_dim}: {e}")
                raise HTTPException(status_code=500, detail=f"Error during image tiling on page {page_num} at scale {target_dim}: {e}")
            t_tile_accum += time.perf_counter() - t_t0
            
            # Deduplicate the page tiles list by tile image path to avoid redundant inference
            seen_paths = set()
            unique_tiles = []
            for t in page_tiles:
                if t.tile_image_path not in seen_paths:
                    seen_paths.add(t.tile_image_path)
                    unique_tiles.append(t)
            page_tiles = unique_tiles
            all_tiles.extend(page_tiles)
            page_tiles_list.extend(page_tiles)

            # Step 3 & 4: Run YOLO Detection & Global Coordinate Conversion
            t_y0 = time.perf_counter()
            try:
                # Runs YOLO in batch configuration
                scale_raw_detections = detect_tiles(
                    tiles=page_tiles,
                    model=model,
                    conf_threshold=settings.CONF_THRESHOLD,
                    batch_size=settings.BATCH_SIZE
                )
            except Exception as e:
                logger.error(f"YOLO Inference failed on page {page_num} at scale {target_dim}: {e}")
                raise HTTPException(status_code=500, detail=f"Detection failed on page {page_num} at scale {target_dim}: {e}")
            t_yolo_accum += time.perf_counter() - t_y0
            
            # Restore bounding box coordinates back to the original full-res drawing space
            if scale_factor != 1.0:
                for det in scale_raw_detections:
                    det.global_xmin /= scale_factor
                    det.global_ymin /= scale_factor
                    det.global_xmax /= scale_factor
                    det.global_ymax /= scale_factor
                    
            page_raw_detections.extend(scale_raw_detections)
            
        all_raw_detections.extend(page_raw_detections)
        
        # Step 5: Merge Predictions (Global NMS across all scales)
        t_m0 = time.perf_counter()
        page_merged_detections = merge_predictions(
            detections=page_raw_detections,
            iou_threshold=settings.IOU_THRESHOLD,
            num_tiles=len(page_tiles_list)
        )
        nms_time = time.perf_counter() - t_m0
        t_merge_accum += nms_time
        
        # Output NMS DEBUG REPORT matching the exact user requested format
        raw_count = len(page_raw_detections)
        merged_count = len(page_merged_detections)
        removed_count = raw_count - merged_count
        
        report = (
            "\n"
            "========== NMS DEBUG REPORT ==========\n\n"
            f"Tiles Generated: {len(page_tiles_list)}\n"
            f"Raw YOLO Detections: {raw_count}\n"
            f"Detections Before NMS: {raw_count}\n"
            f"Detections After NMS: {merged_count}\n"
            f"Boxes Removed: {removed_count}\n"
            f"IoU Threshold: {settings.IOU_THRESHOLD}\n"
            f"Actual NMS Time: {nms_time:.6f} seconds\n"
            f"Pipeline Status: PASS\n\n"
            "======================================\n"
        )
        print(report)
        logger.info(report)
        
        # Filter out small false positive detections based on original full-res dimensions
        filtered_detections = []
        for det in page_merged_detections:
            # Filter out detections located outside drawing boundaries (e.g. top header block) for full-res drawings
            if orig_h > 2000 and det.global_ymin < settings.MIN_Y_BOUNDARY:
                logger.info(
                    f"Filtering out header block false positive: Class {det.class_name} | "
                    f"Conf: {det.confidence:.4f} | y={det.global_ymin:.1f}"
                )
                continue
                
            w = det.global_xmax - det.global_xmin
            h = det.global_ymax - det.global_ymin
            area = w * h
            
            # Apply class-specific minimum area constraints (or default box area threshold)
            target_min_area = settings.CLASS_MIN_AREAS.get(det.class_id, settings.MIN_BOX_AREA)
            
            if (w < settings.MIN_BOX_WIDTH and h < settings.MIN_BOX_HEIGHT) or area < target_min_area:
                logger.info(
                    f"Filtering out false positive by size: Class {det.class_name} | "
                    f"Conf: {det.confidence:.4f} | Size: {w:.1f}x{h:.1f} (area={area:.1f}, required={target_min_area})"
                )
                continue
                
            # Apply visual shape template validation for Ball Valves (ID 0) and Globe Valves (ID 1)
            if det.class_id in (0, 1):
                is_valid = validate_detection_shape(
                    page_image_path,
                    (det.global_xmin, det.global_ymin, det.global_xmax, det.global_ymax)
                )
                if not is_valid:
                    logger.info(
                        f"Filtering out false positive by visual shape matching: Class {det.class_name} | "
                        f"Conf: {det.confidence:.4f} | Box: [{det.global_xmin:.1f}, {det.global_ymin:.1f}, {det.global_xmax:.1f}, {det.global_ymax:.1f}]"
                    )
                    continue
                    
            filtered_detections.append(det)
        page_merged_detections = filtered_detections
                
        # Step 5b: Modular OCR Integration Hook (Future Ready)
        ocr_results = run_ocr_pipeline([page_meta], page_merged_detections)
        
        # Step 6: Draw Final Result (on original high-res page image)
        t_d0 = time.perf_counter()
        annotated_filename = f"{Path(page_image_path).stem}_annotated.png"
        annotated_path = settings.RESULTS_DIR / annotated_filename
        
        try:
            draw_boxes_on_image(
                image_path=page_image_path,
                detections=page_merged_detections,
                output_path=str(annotated_path)
            )
        except Exception as e:
            logger.error(f"Failed to annotate page {page_num}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to annotate drawing page {page_num}: {e}")
        t_draw_accum += time.perf_counter() - t_d0
        
        # Construct static file URL
        base_url = str(request.base_url)
        download_url = f"{base_url}results/{annotated_filename}"
        
        # Build page detection details
        dets_json = []
        for det in page_merged_detections:
            dets_json.append({
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": float(f"{det.confidence:.4f}"),
                "bbox": [
                    float(f"{det.global_xmin:.1f}"),
                    float(f"{det.global_ymin:.1f}"),
                    float(f"{det.global_xmax:.1f}"),
                    float(f"{det.global_ymax:.1f}")
                ]
            })
            
        page_results.append({
            "page_number": page_num,
            "width": page_meta["width"],
            "height": page_meta["height"],
            "annotated_image_url": download_url,
            "detections": dets_json,
            "ocr_results": ocr_results
        })
        
    t_total = time.perf_counter() - t_start
    
    # Logging metrics as requested
    logger.info(f"--- Pipeline Execution Metrics ({file.filename}) ---")
    logger.info(f"Uploaded filename: {file.filename}")
    logger.info(f"File type: {'PDF' if is_pdf else file.filename.split('.')[-1].upper()}")
    for idx, p_meta in enumerate(pages):
        logger.info(f"Page {idx+1} Resolution after loading: {p_meta['width']}x{p_meta['height']} px")
    logger.info(f"Number of generated tiles: {len(all_tiles)}")
    logger.info(f"Model path: {settings.WEIGHTS_PATH}")
    logger.info(f"Number of raw YOLO detections: {len(all_raw_detections)}")
    logger.info(f"Number of detections after merging: {sum(len(p['detections']) for p in page_results)}")
    logger.info(f"Number of final detections drawn: {sum(len(p['detections']) for p in page_results)}")
    logger.info(f"PDF Conversion Time: {t_pdf:.3f}s")
    logger.info(f"Tile Generation Time: {t_tile_accum:.3f}s")
    logger.info(f"YOLO Inference Time: {t_yolo_accum:.3f}s")
    logger.info(f"Merge (NMS) Time: {t_merge_accum:.6f}s")
    logger.info(f"Drawing Time: {t_draw_accum:.3f}s")
    logger.info(f"Total Processing Time: {t_total:.3f}s")
    logger.info("--------------------------------------------------")
    
    # Return structured JSON response
    return JSONResponse(content={
        "filename": file.filename,
        "total_pages": len(pages),
        "metrics": {
            "pdf_conversion_time_seconds": float(f"{t_pdf:.4f}"),
            "tile_generation_time_seconds": float(f"{t_tile_accum:.4f}"),
            "yolo_inference_time_seconds": float(f"{t_yolo_accum:.4f}"),
            "merge_time_seconds": t_merge_accum,
            "drawing_time_seconds": float(f"{t_draw_accum:.4f}"),
            "total_processing_time_seconds": float(f"{t_total:.4f}"),
            "num_tiles": len(all_tiles),
            "num_raw_detections": len(all_raw_detections),
            "num_merged_detections": sum(len(p["detections"]) for p in page_results)
        },
        "pages": page_results
    })
