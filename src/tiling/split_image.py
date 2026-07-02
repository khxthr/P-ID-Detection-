import os
# pyrefly: ignore [missing-import]
import cv2
import logging
# pyrefly: ignore [missing-import]
import numpy as np
from typing import List
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class TileMetadata:
    """Metadata representing a single cropped image tile."""
    tile_id: str
    page_number: int
    offset_x: int
    offset_y: int
    width: int
    height: int
    tile_image_path: str

def get_offsets(dimension_size: int, tile_size: int, stride: int) -> List[int]:
    """
    Generates starting pixel offsets for tiling along a single dimension.
    If the dimension is larger than tile_size, the final tile is aligned 
    to the boundary to avoid truncated tiles.
    """
    if dimension_size <= tile_size:
        return [0]
        
    offsets = []
    curr = 0
    while curr + tile_size <= dimension_size:
        offsets.append(curr)
        curr += stride
        
    # Ensure the last window aligns with the edge if we haven't reached it
    if offsets[-1] + tile_size < dimension_size:
        offsets.append(dimension_size - tile_size)
        
    return offsets

def crop_and_pad_tile(image: np.ndarray, x: int, y: int, tile_size: int) -> np.ndarray:
    """
    Crops a tile from the image. If the tile falls outside the image boundary
    (e.g., when the image is smaller than tile_size), it pads the remaining area
    with a white background to preserve the engineering drawing's default appearance.
    """
    img_h, img_w = image.shape[:2]
    
    x1, y1 = x, y
    x2 = min(x1 + tile_size, img_w)
    y2 = min(y1 + tile_size, img_h)
    
    crop = image[y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[:2]
    
    # If it's already tile_size x tile_size, return directly
    if crop_h == tile_size and crop_w == tile_size:
        return crop
        
    # Pad tile with white background (255)
    if len(image.shape) == 3:
        padded = np.ones((tile_size, tile_size, image.shape[2]), dtype=image.dtype) * 255
        padded[0:crop_h, 0:crop_w] = crop
    else:
        padded = np.ones((tile_size, tile_size), dtype=image.dtype) * 255
        padded[0:crop_h, 0:crop_w] = crop
        
    return padded

def split_page_image(
    image_path: str,
    page_number: int,
    output_dir: str,
    tile_size: int = 1024,
    overlap_pct: float = 0.20
) -> List[TileMetadata]:
    """
    Splits a single page image into overlapping tiles.
    
    Args:
        image_path: Path to the page PNG image.
        page_number: 1-indexed page number of the drawing.
        output_dir: Folder to save the generated tile images.
        tile_size: Height and width of the square tiles.
        overlap_pct: Percent of overlap between adjacent tiles (e.g. 0.20 = 20%).
        
    Returns:
        A list of TileMetadata objects containing coordinates, paths, and identifiers.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Page image file not found at: {image_path}")
        
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image at: {image_path}")
        
    img_h, img_w = image.shape[:2]
    overlap_px = int(tile_size * overlap_pct)
    stride = tile_size - overlap_px
    
    if stride <= 0:
        raise ValueError(f"Invalid stride configuration. Tile size ({tile_size}) must be greater than overlap ({overlap_px}).")
        
    x_offsets = get_offsets(img_w, tile_size, stride)
    y_offsets = get_offsets(img_h, tile_size, stride)
    
    os.makedirs(output_dir, exist_ok=True)
    tiles_meta = []
    
    tile_idx = 0
    image_name = Path(image_path).stem
    
    for y in y_offsets:
        for x in x_offsets:
            tile_id = f"{image_name}_tile_{tile_idx}_{x}_{y}"
            tile_filename = f"{tile_id}.png"
            tile_path = os.path.join(output_dir, tile_filename)
            
            # Crop tile and pad if necessary
            tile_image = crop_and_pad_tile(image, x, y, tile_size)
            
            # Save tile to disk
            cv2.imwrite(tile_path, tile_image)
            
            # Record metadata
            meta = TileMetadata(
                tile_id=tile_id,
                page_number=page_number,
                offset_x=x,
                offset_y=y,
                width=tile_size,
                height=tile_size,
                tile_image_path=tile_path
            )
            tiles_meta.append(meta)
            tile_idx += 1
            
    logger.info(f"Split page {page_number} ({img_w}x{img_h}) into {len(tiles_meta)} tiles of size {tile_size} with {overlap_pct*100}% overlap.")
    return tiles_meta
