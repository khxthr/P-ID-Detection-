import os
# pyrefly: ignore [missing-import]
import fitz  # PyMuPDF
import logging
from typing import List, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)

def pdf_to_images(pdf_path: str, output_dir: str, dpi: int = 300) -> List[Dict[str, Any]]:
    """
    Converts a PDF file into high-resolution PNG images, one for each page.
    
    Args:
        pdf_path: Path to the input PDF file.
        output_dir: Directory where the generated PNG images will be saved.
        dpi: Dots Per Inch for rendering (default is 300 for high resolution).
        
    Returns:
        A list of dictionaries containing:
            - "page_number": int (1-indexed)
            - "image_path": str (path to the saved PNG)
            - "width": int (width of the rendered image in pixels)
            - "height": int (height of the rendered image in pixels)
            
    Raises:
        FileNotFoundError: If the input PDF file does not exist.
        ValueError: If the PDF is empty or corrupted.
        Exception: For general processing and rendering errors.
    """
    path_obj = Path(pdf_path)
    if not path_obj.exists() or not path_obj.is_file():
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")
        
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Opening PDF file: {pdf_path}")
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Failed to open or parse PDF file {pdf_path}: {e}")
        raise ValueError(f"Failed to parse PDF file (possibly corrupted): {e}")
        
    total_pages = len(doc)
    if total_pages == 0:
        logger.error(f"PDF file is empty: {pdf_path}")
        raise ValueError("The provided PDF file contains 0 pages.")
        
    page_images = []
    
    for page_idx in range(total_pages):
        page_num = page_idx + 1
        logger.info(f"Rendering page {page_num}/{total_pages} at {dpi} DPI...")
        try:
            page = doc.load_page(page_idx)
            # Render page to a pixmap (pixel map) using the specified DPI
            pix = page.get_pixmap(dpi=dpi)
            
            # Formulate the output path
            pdf_name = path_obj.stem
            out_filename = f"{pdf_name}_page_{page_num}.png"
            out_path = os.path.join(output_dir, out_filename)
            
            # Save the pixmap as PNG
            pix.save(out_path)
            
            page_images.append({
                "page_number": page_num,
                "image_path": out_path,
                "width": pix.width,
                "height": pix.height
            })
            logger.info(f"Successfully saved page {page_num} to {out_path} ({pix.width}x{pix.height} px)")
            
        except Exception as e:
            logger.error(f"Error rendering page {page_num}: {e}")
            # Ensure the open document is closed in case of failures
            doc.close()
            raise Exception(f"Failed to render PDF page {page_num}: {e}")
            
    doc.close()
    return page_images
