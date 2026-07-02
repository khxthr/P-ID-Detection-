# P&ID Symbol Detection using YOLO11

A professional, modular AI/ML pipeline for detecting and localizing symbols (such as **Ball Valves**, **Globe Valves**, and **Reducers**) in high-resolution Piping and Instrumentation Diagrams (P&IDs) using YOLO11. The project features an interactive web dashboard for uploading documents and viewing predictions in real-time, along with a structured REST API backend built on FastAPI.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Workflow Architecture](#workflow-architecture)
3. [Technologies Used](#technologies-used)
4. [Folder Structure](#folder-structure)
5. [Installation Guide](#installation-guide)
   - [Windows Setup](#windows-setup)
   - [macOS Setup](#macos-setup)
6. [Running the Application](#running-the-application)
7. [Model Setup](#model-setup)
8. [Usage Guide](#usage-guide)
9. [Configuration Parameters](#configuration-parameters)
10. [Troubleshooting](#troubleshooting)
11. [Future Improvements (Roadmap)](#future-improvements-roadmap)

---

## Project Overview

Piping and Instrumentation Diagrams (P&IDs) are complex engineering drawings that contain thousands of symbols, lines, and text labels. Manually digitizing or auditing these drawings is a time-consuming and error-prone process. 

This project provides an automated tool to detect and catalog key P&ID symbols. By implementing a high-resolution sliding-window tiling approach, this pipeline overcomes the typical resolution-loss issues encountered when feeding giant engineering schematics directly into standard computer vision models.

### Key Features
- **High-Resolution Processing**: Handles giant PDFs and multi-megapixel images without scaling them down to the point of losing small symbols.
- **Overlapping Image Tiling**: Automatically splits large drawings into 1024×1024 px tiles with configurable overlap to prevent border-line symbol cutoffs.
- **Unified YOLO11 Inference**: Batches tiles together for fast inference using a custom-trained YOLO11s model.
- **Global NMS (Non-Maximum Suppression)**: Re-maps tile detections to original coordinate space and merges overlapping boxes seamlessly.
- **FastAPI Backend & Vanilla Web Frontend**: Provides a sleek web-based interactive interface served directly from the backend server.
- **Structured Data Export**: Outputs both a visually annotated high-res PNG and a structured JSON metadata report of all detected symbols.

---

## Workflow Architecture

The following block diagram illustrates the complete processing pipeline of the application:

```text
       User Uploads Drawing (PDF / PNG / JPG / JPEG)
                            ↓
          PDF to Image Conversion (if PDF input)
                            ↓
                  High-Resolution Image
                            ↓
      Automatic Image Tiling (1024×1024 px with overlap)
                            ↓
             YOLO11 Inference on Every Tile
                            ↓
            Merge Detections using Global NMS
                            ↓
        Draw Detections on Original Full-Size Image
                            ↓
         Return Annotated Image + JSON Results
```

---

## Technologies Used

- **Core Language**: Python 3.10+
- **REST Framework**: FastAPI & Uvicorn (Asynchronous API gateway)
- **Computer Vision & ML**: 
  - Ultralytics YOLO11 (Symbol detection)
  - PyTorch (Hardware acceleration and runtime execution)
  - OpenCV (Image processing and bounding box visualization)
  - NumPy (Array manipulations)
- **Document Processing**: PyMuPDF (High-speed PDF rasterization)
- **Frontend Layer**: Vanilla HTML5, CSS3, and JavaScript (Served statically by FastAPI)

---

## Folder Structure

```text
Ig Project/
├── dataset/                  # Symbol dataset containing training images & labels
├── docs/                     # Reference documents and notes
├── src/                      # Source Code Directory
│   ├── api/                  # REST API routes and endpoint controllers
│   │   └── routes.py
│   ├── config/               # Settings, directories, and configuration values
│   │   └── settings.py
│   ├── detection/            # Tile inference logic and post-detection filters
│   │   ├── detect_tiles.py
│   │   └── shape_filter.py
│   ├── draw/                 # Visual annotation tools and color palettes
│   │   └── draw_boxes.py
│   ├── evaluation/           # Validation scripts for testing mAP metrics
│   │   └── validate.py
│   ├── inference/            # Prediction wrappers for Ultralytics YOLO
│   │   └── predict.py
│   ├── merge/                # Overlap merging via Global NMS (Non-Maximum Suppression)
│   │   └── merge_predictions.py
│   ├── ocr/                  # Hook placeholders for future OCR tag-extraction
│   │   ├── ocr_pipeline.py
│   │   └── test_ocr.py
│   ├── pdf/                  # PyMuPDF rasterizer for PDF rendering
│   │   └── pdf_to_image.py
│   ├── services/             # Centralized singleton services (InferenceService)
│   │   └── inference_service.py
│   ├── static/               # Frontend Assets (HTML Dashboard, JS, CSS)
│   │   ├── index.html
│   │   ├── style.css
│   │   └── app.js
│   ├── tiling/               # Image splitting and coordinate offset calculations
│   │   └── split_image.py
│   ├── training/             # Scripts for model training runs
│   │   └── train.py
│   ├── utils/                # General script helpers and dataset converters
│   │   ├── prepare_dataset.py
│   │   └── test_pipeline.py
│   └── main.py               # Application entry point (FastAPI Setup & Lifespan)
├── weights/                  # Custom trained YOLO weights
│   └── best.pt               # Trained YOLO11s model (Required for execution)
├── LICENSE                   # Project license
├── requirements.txt          # Python dependency list
├── .gitignore                # Git ignore configuration
├── uploads/                  # Temp directory for uploads (Created on-demand, ignored)
├── tiles/                    # Temp directory for image tiles (Created on-demand, ignored)
├── results/                  # Temp directory for annotated outputs (Created on-demand, ignored)
├── logs/                     # Temp directory for application logs (Created on-demand, ignored)
└── runs/                     # YOLO train/predict run outputs (Ignored)
```

---

## Installation Guide

The project is designed to run self-contained on your system. 

> [!NOTE]
> The built-in frontend is static files served directly by the backend at `http://localhost:8000/`. You **DO NOT** need to install Node.js, run `npm install`, or manage node dev servers to run this application!

---

### Windows Setup

#### Prerequisites
Ensure the following tools are installed on your Windows machine:
1. **Python 3.10+**: Download from [python.org](https://www.python.org/downloads/). During installation, make sure to check the box for **"Add Python to PATH"**.
2. **Git**: Download from [git-scm.com](https://git-scm.com/) (Required for cloning the repository and source control).

#### Verification
Open a Command Prompt (`cmd`) or PowerShell window and verify the installations:
```cmd
python --version
git --version
```

#### Step-by-Step Installation
1. **Clone the Repository**:
   ```cmd
   git clone <repository_url>
   cd "Ig Project"
   ```
2. **Create a Python Virtual Environment**:
   ```cmd
   python -m venv .venv
   ```
3. **Activate the Virtual Environment**:
   - In Command Prompt (`cmd`):
     ```cmd
     .venv\Scripts\activate
     ```
   - In PowerShell (see [Troubleshooting](#windows-execution-policy) if script execution is blocked):
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
4. **Upgrade Package Installer**:
   ```cmd
   python -m pip install --upgrade pip
   ```
5. **Install Python Dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```
6. **Ensure Model Weights Exist**:
   Confirm that your trained weights file `best.pt` is located in the `weights/` directory:
   `weights/best.pt`

---

### macOS Setup

#### Prerequisites
Ensure the following tools are installed on your Mac:
1. **Homebrew** (Package manager): If not installed, run:
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
2. **Python 3.10+**: Install via Homebrew:
   ```bash
   brew install python
   ```
3. **Git**: Check or install via brew:
   ```bash
   brew install git
   ```

#### Verification
Open a Terminal window and verify the environment:
```bash
python3 --version
git --version
```

#### Step-by-Step Installation
1. **Clone the Repository**:
   ```bash
   git clone <repository_url>
   cd "Ig Project"
   ```
2. **Create a Python Virtual Environment**:
   ```bash
   python3 -m venv .venv
   ```
3. **Activate the Virtual Environment**:
   ```bash
   source .venv/bin/activate
   ```
4. **Upgrade Package Installer**:
   ```bash
   python -m pip install --upgrade pip
   ```
5. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
6. **Ensure Model Weights Exist**:
   Confirm that your trained weights file `best.pt` is located in the `weights/` directory:
   `weights/best.pt`

---

## Running the Application

To run the application, navigate to the project directory, ensure your virtual environment is active, and launch the backend server.

### 1. Launching the Backend Server
Run the main script wrapper directly:
```bash
python main.py
```
*Alternatively, you can start the server via Uvicorn:*
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Accessing the Application
- **Interactive Web UI**: Open your browser and go to [http://localhost:8000](http://localhost:8000).
- **Interactive REST API Docs (Swagger)**: View endpoints and parameters at [http://localhost:8000/docs](http://localhost:8000/docs).
- **System Health Check**: Check device and model details at [http://localhost:8000/health](http://localhost:8000/health).

---

## Model Setup

### Custom Model Weights
The backend pre-loads and caches custom YOLO weights on startup. The trained model weights must be placed at:
`weights/best.pt`

> [!IMPORTANT]
> **No training is required to run the application.** The repository includes the fully pre-trained YOLO11s model (`best.pt`) optimized for P&ID drawings containing ball valves, globe valves, and reducers.

### How to Change the Model Path
If you train a new model or wish to use alternative weights, you can update the path in one of two ways:
1. **Edit Settings File**:
   Open [settings.py](file:///Users/khxthr/Documents/Ig%20Project/src/config/settings.py) and change `WEIGHTS_PATH` (line 30):
   ```python
   WEIGHTS_PATH: Path = BASE_DIR / "weights" / "your_model_name.pt"
   ```
2. **Use Environment Variables**:
   Launch the application with a custom `WEIGHTS_PATH` environment variable:
   - On Linux/macOS:
     ```bash
     export WEIGHTS_PATH="weights/your_model_name.pt"
     python main.py
     ```
   - On Windows:
     ```cmd
     set WEIGHTS_PATH=weights\your_model_name.pt
     python main.py
     ```

---

## Usage Guide

1. **Open the Web UI** ([http://localhost:8000](http://localhost:8000)).
2. **Upload a Drawing**: Click the upload area or drag and drop a drawing.
   - **Supported Input Formats**:
     - **PDF** (P&ID Schematics - automatically rasterized at 300 DPI)
     - **PNG**
     - **JPG / JPEG**
3. **Execution**: The pipeline automatically processes the drawing (PDF-to-Image conversion, split tiling, YOLO inference, Global NMS, and drawing bounding boxes).
4. **View Outputs**:
   - **Annotated Visual Image**: Review the drawing on the interactive map canvas. Detected symbols are highlighted with color-coded bounding boxes:
     - **Ball Valve**: Blue
     - **Globe Valve**: Green
     - **Reducer**: Violet/Magenta
   - **JSON Metadata**: Explore the raw coordinates, confidence values, and class tags returned by the model.
5. **Download Options**: Download the processed PNG drawing or the raw JSON results directly from the sidebar.

---

## Configuration Parameters

All pipeline settings are controlled in [settings.py](file:///Users/khxthr/Documents/Ig%20Project/src/config/settings.py). Key parameters include:

- **`TILE_SIZE` (1024)**: Size (width and height in pixels) of the image patches cropped for inference.
- **`OVERLAP_PCT` (0.20)**: The fraction of overlap between neighboring tiles (20%). Keeps symbols at the border of tiles from being split.
- **`CONF_THRESHOLD` (0.01)**: Base threshold passed to the YOLO predictor. Keeps low-confidence candidates for subsequent boundary filters.
- **`CLASS_THRESHOLDS`**: Class-specific confidence filtering (Ball Valve: `0.15`, Globe Valve: `0.05`, Reducer: `0.14`) to optimize precision and recall metrics.
- **`MAX_DETECTION_DIM` (3072)**: Re-scales massive images above this ceiling before inference to save memory.
- **`MIN_Y_BOUNDARY` (560)**: Ignores detections below this pixel row coordinate (used to filter out the legends, tables, and title blocks at the bottom of standard drawings).
- **`CLASS_MIN_AREAS` (Reducer: 800)**: Filters out false positives below this box area (in pixels) to avoid letters, lines, and noise being categorized as symbols.

---

## Troubleshooting

### ModuleNotFoundError
- **Symptom**: `ModuleNotFoundError: No module named 'fastapi'` (or other package).
- **Solution**: Ensure your virtual environment is activated before starting the server. You should see `(.venv)` in your terminal prompt. If active, re-run `pip install -r requirements.txt`.

### Windows Execution Policy
- **Symptom**: Error when running `.venv\Scripts\Activate.ps1`: `Script execution is disabled on this system`.
- **Solution**: Open PowerShell as Administrator and run the following command to allow execution for the current process:
  ```powershell
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
  ```

### macOS MPS Acceleration Issues
- **Symptom**: PyTorch throws device errors related to `mps` on Apple Silicon Macs.
- **Solution**: Metal Performance Shaders require macOS 12.3+. If you encounter compatibility errors, override it to CPU mode before running the server:
  ```bash
  export DEVICE=cpu
  python main.py
  ```

### Port Already In Use
- **Symptom**: Backend crashes on startup with `[Errno 10048] address already in use (0.0.0.0, 8000)`.
- **Solution**: Find and kill the process bound to port 8000.
  - On Windows:
    ```cmd
    netstat -ano | findstr :8000
    taskkill /PID <PID> /F
    ```
  - On macOS:
    ```bash
    lsof -i :8000
    kill -9 <PID>
    ```
  - Alternatively, change the port in Uvicorn startup commands:
    ```bash
    uvicorn main:app --port 8001
    ```

### Missing Weights
- **Symptom**: App crashes on startup with `FileNotFoundError: YOLO weights file not found`.
- **Solution**: Check that the weights file `best.pt` exists in the `weights/` directory.

### Frontend Fails to Connect
- **Symptom**: Drawing upload fails or gets stuck.
- **Solution**: Open your browser developer console (F12) and inspect network logs. Ensure the backend is reachable, running on port 8000, and CORS is allowed (`allow_origins=["*"]`).

---

## Future Improvements (Roadmap)

1. **OCR Enhancement**: Integrate specialized OCR libraries (like EasyOCR or PaddleOCR) into the `ocr_pipeline.py` hook to extract text tags and link them directly to nearby valves.
2. **More P&ID Symbols**: Collect training data for additional diagram symbols (e.g. check valves, control valves, pumps, flow meters, instruments).
3. **Inference Speedups**: Export the YOLO model to TensorRT or ONNX Runtime to speed up batched tile prediction.
4. **Cloud Deployment**: Package the application with Docker and deploy to cloud platforms (such as Google Cloud Run, AWS ECS, or Azure Web App) with GPU instances.
5. **Multi-page PDF support**: Process documents with multiple sheets and show a tabbed selection view in the frontend dashboard.
6. **API Authentication**: Implement secure JWT/OAuth2 user validation endpoints to protect route requests.
