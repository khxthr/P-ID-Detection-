import os
import logging
from pathlib import Path
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from src.config.settings import settings

logger = logging.getLogger(__name__)

class InferenceService:
    """
    Singleton service class to manage and run YOLOv11 model inference.
    Ensures the model is loaded exactly once and shared globally.
    """
    _instance = None
    _model = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(InferenceService, cls).__new__(cls, *args, **kwargs)
        return cls._instance

    def initialize(self, weights_path: str = None) -> YOLO:
        """
        Preloads and caches the YOLO model weights on the configured accelerator device.
        """
        if self._model is None:
            path = weights_path or str(settings.WEIGHTS_PATH)
            resolved_path = Path(path).resolve()
            logger.info("=========================================")
            logger.info("Loading YOLO model:")
            logger.info(f"{resolved_path}")
            logger.info("=========================================")
            
            if not resolved_path.exists():
                raise FileNotFoundError(f"YOLO weights file not found at: {resolved_path}")
                
            try:
                self._model = YOLO(str(resolved_path))
                self._model.to(settings.DEVICE)
                logger.info(f"YOLO model successfully loaded and cached on device: {settings.DEVICE}")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                raise RuntimeError(f"Failed to load YOLO model: {e}")
        return self._model

    def get_model(self) -> YOLO:
        """
        Retrieves the preloaded YOLO model instance. Initialises it if not already loaded.
        """
        if self._model is None:
            self.initialize()
        return self._model

    def predict(self, source, conf: float, imgsz: int = 1024, save: bool = False, **kwargs):
        """
        Executes YOLO inference with standard centralized parameters, allowing custom overrides.
        """
        model = self.get_model()
        
        # Build default parameters
        params = {
            "source": source,
            "conf": conf,
            "imgsz": imgsz,
            "device": settings.DEVICE,
            "verbose": True,  # Keep verbose True to print output directory "Results saved to ..."
            "save": save,
            "exist_ok": True
        }
        
        # Default project to BASE_DIR / "runs" and name to "detect/predict" to avoid
        # Ultralytics relative path duplication bug (prepending RUNS_DIR/task to relative project paths)
        params["project"] = str(settings.BASE_DIR / "runs")
        params["name"] = "detect/predict"
        
        # Apply custom caller overrides (including task, project, name, exist_ok, verbose, etc.)
        params.update(kwargs)
        
        # Ensure project path is absolute to prevent Ultralytics from prepending default runs/detect path
        if "project" in params and params["project"]:
            proj_path = Path(params["project"])
            if not proj_path.is_absolute():
                params["project"] = str((settings.BASE_DIR / proj_path).resolve())
                
        return model.predict(**params)

# Global service instance
inference_service = InferenceService()
