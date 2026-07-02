import logging
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager
# pyrefly: ignore [missing-import]
from fastapi import FastAPI, Request
# pyrefly: ignore [missing-import]
from fastapi.responses import JSONResponse, FileResponse
# pyrefly: ignore [missing-import]
from fastapi.staticfiles import StaticFiles
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
# pyrefly: ignore [missing-import]
from ultralytics import YOLO

from src.config.settings import settings
from src.api.routes import router as api_router
from src.services.inference_service import inference_service

# Setup rotating logging to stdout and logs/app.log
def setup_logging() -> None:
    settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = settings.LOGS_DIR / "app.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[
            RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5),
            logging.StreamHandler()
        ]
    )

setup_logging()
logger = logging.getLogger("pid_service")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Asynchronous lifespan manager to execute setup and teardown tasks.
    Preloads and caches the custom-trained YOLO model to speed up execution of requests.
    """
    logger.info("Starting up P&ID Analysis backend service...")
    
    try:
        # Load custom weights via centralized InferenceService
        model = inference_service.initialize()
        app.state.model = model
        logger.info("YOLO model successfully loaded and cached in application state.")
    except Exception as e:
        logger.critical(f"CRITICAL: Failed to load YOLO model: {e}", exc_info=True)
        app.state.model = None
            
    yield
    
    logger.info("Shutting down application. Cleaning cache...")
    app.state.model = None

# Initialize FastAPI application with modern lifespan context manager
app = FastAPI(
    title="AI-Powered P&ID Symbol Detection backend",
    description="Production-ready backend utilizing FastAPI, PyMuPDF, and YOLO11 to analyze Piping and Instrumentation Diagrams.",
    version="1.0.0",
    lifespan=lifespan
)

# Allow CORS (cross-origin resource sharing) for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware to prevent browser caching of static assets
@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# Register endpoints under prefix
app.include_router(api_router, tags=["Pipeline"])

# Serve annotated images folder dynamically for downloads
settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/results", StaticFiles(directory=str(settings.RESULTS_DIR)), name="results")

# Serve frontend static assets (CSS, JS)
app.mount("/static", StaticFiles(directory="src/static"), name="static")

@app.get("/")
async def serve_frontend():
    """Serves the main frontend dashboard."""
    return FileResponse("src/static/index.html")

# Global exception handlers to catch errors and return structured JSON
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception caught on endpoint {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal server error occurred during P&ID processing.",
            "error_type": type(exc).__name__,
            "message": str(exc)
        }
    )

@app.get("/health", tags=["System"])
async def health_check(request: Request):
    """Service health indicator and device inspector."""
    model_loaded = hasattr(request.app.state, "model") and request.app.state.model is not None
    return {
        "status": "healthy",
        "device": settings.DEVICE,
        "model_loaded": model_loaded,
        "tile_size": settings.TILE_SIZE,
        "overlap_pct": settings.OVERLAP_PCT,
        "stride": settings.STRIDE
    }

if __name__ == "__main__":
    # pyrefly: ignore [missing-import]
    import uvicorn
    # Start the server on port 8000
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, reload_dirs=["src"])
