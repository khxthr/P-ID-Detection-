import os
import logging
from pathlib import Path
# pyrefly: ignore [missing-import]
import torch

class Settings:
    """Application settings and configuration parameters for the P&ID analysis pipeline."""
    
    # Base directory (project root)
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    
    # Directory Configuration
    UPLOAD_DIR: Path = BASE_DIR / os.getenv("UPLOAD_DIR", "uploads")
    TILE_DIR: Path = BASE_DIR / os.getenv("TILE_DIR", "tiles")
    RESULTS_DIR: Path = BASE_DIR / os.getenv("RESULTS_DIR", "results")
    WEIGHTS_DIR: Path = BASE_DIR / os.getenv("WEIGHTS_DIR", "weights")
    LOGS_DIR: Path = BASE_DIR / os.getenv("LOGS_DIR", "logs")
    
    # PDF Rendering Config
    DPI: int = int(os.getenv("DPI", 300))
    
    # Tiling Configuration
    TILE_SIZE: int = int(os.getenv("TILE_SIZE", 1024))
    OVERLAP_PCT: float = float(os.getenv("OVERLAP_PCT", 0.20))
    
    # YOLO Model Detection Config
    CONF_THRESHOLD: float = float(os.getenv("CONF_THRESHOLD", 0.01)) # Set low so class-specific thresholds filter them
    IOU_THRESHOLD: float = float(os.getenv("IOU_THRESHOLD", 0.50))
    WEIGHTS_PATH: Path = BASE_DIR / "weights" / "best.pt"
    YOLO_IMGSZ: int = int(os.getenv("YOLO_IMGSZ", 1024))
    
    # Class-specific confidence thresholds matching training evaluation settings
    CLASS_THRESHOLDS = {
        0: 0.15,   # Ball Valve (lowered from 0.30 to increase recall)
        1: 0.05,   # Globe Valve (raised from 0.01 to filter out false positives)
        2: 0.14    # Reducer (lowered to retain 0.24 true reducer, false positives filtered by boundary)
    }
    
    # Scale normalization limit (resizes high-res images to fit inside this dimension for inference)
    MAX_DETECTION_DIM: int = int(os.getenv("MAX_DETECTION_DIM", 3072))
    
    # Batch size for YOLO tile inference
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", 16))
    
    # Minimum bounding box sizes in original full-res pixels to filter out false positives
    MIN_BOX_WIDTH: int = int(os.getenv("MIN_BOX_WIDTH", 0))
    # Class-specific minimum box area in full-res pixels (filters out character/line false positives)
    CLASS_MIN_AREAS = {
        2: 800  # Reducer: requires at least 800 pixels area to avoid character noise
    }
    MIN_BOX_HEIGHT: int = int(os.getenv("MIN_BOX_HEIGHT", 0))
    MIN_BOX_AREA: int = int(os.getenv("MIN_BOX_AREA", 0))
    MIN_Y_BOUNDARY: int = int(os.getenv("MIN_Y_BOUNDARY", 560))
    
    @property
    def DEVICE(self) -> str:
        """Dynamically detect and return the best available hardware accelerator."""
        env_device = os.getenv("DEVICE")
        if env_device:
            return env_device
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    
    @property
    def STRIDE(self) -> int:
        """Calculate the slide stride based on tile size and overlap percentage."""
        return int(self.TILE_SIZE - (self.TILE_SIZE * self.OVERLAP_PCT))

    def ensure_directories(self) -> None:
        """Create standard application folders if they do not exist."""
        directories = [
            self.UPLOAD_DIR,
            self.TILE_DIR,
            self.RESULTS_DIR,
            self.WEIGHTS_DIR,
            self.LOGS_DIR
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

# Global settings instance
settings = Settings()
settings.ensure_directories()
