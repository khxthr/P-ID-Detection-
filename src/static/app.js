document.addEventListener("DOMContentLoaded", () => {
    // UI elements
    const fileInput = document.getElementById("file-input");
    const uploadCard = document.getElementById("upload-card");
    const pipelineCard = document.getElementById("pipeline-card");
    const resultsCard = document.getElementById("results-card");
    const placeholderView = document.getElementById("placeholder-view");
    const drawingImage = document.getElementById("drawing-image");
    const viewerPane = document.getElementById("viewer-pane");
    const deviceNameElement = document.getElementById("device-name");

    // Step elements
    const steps = {
        pdf: document.getElementById("step-pdf"),
        tiling: document.getElementById("step-tiling"),
        yolo: document.getElementById("step-yolo"),
        nms: document.getElementById("step-nms"),
        draw: document.getElementById("step-draw")
    };

    // Zoom and pan state
    let scale = 1;
    let pointX = 0;
    let pointY = 0;
    let isDragging = false;
    let start = { x: 0, y: 0 };
    let jsonObjectURL = null;

    // Initialize server health metrics on load
    fetch("/health")
        .then(res => res.json())
        .then(data => {
            if (deviceNameElement) {
                deviceNameElement.textContent = `Device: ${data.device.toUpperCase()}`;
            }
        })
        .catch(err => console.warn("Failed to reach health endpoint:", err));

    // Drag and Drop triggers
    ["dragenter", "dragover"].forEach(eventName => {
        uploadCard.addEventListener(eventName, (e) => {
            e.preventDefault();
            uploadCard.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        uploadCard.addEventListener(eventName, (e) => {
            e.preventDefault();
            uploadCard.classList.remove("dragover");
        }, false);
    });

    uploadCard.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });

    uploadCard.addEventListener("click", () => {
        fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // File upload logic
    function handleFileUpload(file) {
        const allowedExtensions = [".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"];
        const isAllowed = allowedExtensions.some(ext => file.name.toLowerCase().endsWith(ext));
        if (!isAllowed) {
            alert("Please upload a valid PDF or image file.");
            return;
        }

        // Display selected filename
        const uploadInstruction = document.getElementById("upload-instruction");
        if (uploadInstruction) {
            uploadInstruction.textContent = `Selected: ${file.name}`;
        }

        // Reset UI state
        resetViewer();
        resultsCard.style.display = "none";
        placeholderView.style.display = "none";
        pipelineCard.style.display = "flex";

        const isImage = !file.name.toLowerCase().endsWith(".pdf");

        // Start processing pipeline UI animation steps
        triggerPipelineProgress(isImage);

        const formData = new FormData();
        formData.append("file", file);

        fetch("/upload", {
            method: "POST",
            body: formData
        })
            .then(res => {
                if (!res.ok) {
                    return res.json().then(err => { throw new Error(err.message || err.detail || "Server error"); });
                }
                return res.json();
            })
            .then(data => {
                // Success: mark all pipeline steps completed
                completeAllSteps();
                setTimeout(() => {
                    displayResults(data);
                }, 300);
            })
            .catch(err => {
                console.error("Pipeline failure:", err);
                alert(`Error processing P&ID: ${err.message}`);
                resetToUploadState();
            });
    }

    // Pipeline indicators transitions
    let stepIntervals = [];
    function triggerPipelineProgress(isImage = false) {
        // Reset step classes
        Object.values(steps).forEach(s => {
            s.className = "step";
        });

        // Update first step label based on type
        if (isImage) {
            steps.pdf.innerHTML = '<div class="step-indicator">1</div>Load Uploaded Image';
        } else {
            steps.pdf.innerHTML = '<div class="step-indicator">1</div>Render PDF Page to Image';
        }

        // Page render active immediately
        steps.pdf.classList.add("active");

        const transition = (stepName, delay) => {
            const timeout = setTimeout(() => {
                const prevSteps = {
                    tiling: [steps.pdf],
                    yolo: [steps.pdf, steps.tiling],
                    nms: [steps.pdf, steps.tiling, steps.yolo],
                    draw: [steps.pdf, steps.tiling, steps.yolo, steps.nms]
                };

                // Complete previous steps
                if (prevSteps[stepName]) {
                    prevSteps[stepName].forEach(s => {
                        s.classList.remove("active");
                        s.classList.add("completed");
                    });
                }

                steps[stepName].classList.add("active");
            }, delay);
            stepIntervals.push(timeout);
        };

        transition("tiling", 600);
        transition("yolo", 1500);
        transition("nms", 3000);
        transition("draw", 4500);
    }

    function completeAllSteps() {
        stepIntervals.forEach(clearTimeout);
        stepIntervals = [];
        Object.values(steps).forEach(s => {
            s.className = "step completed";
        });
    }

    function resetToUploadState() {
        stepIntervals.forEach(clearTimeout);
        stepIntervals = [];
        pipelineCard.style.display = "none";
        placeholderView.style.display = "block";

        // Reset instructions paragraph
        const uploadInstruction = document.getElementById("upload-instruction");
        if (uploadInstruction) {
            uploadInstruction.innerHTML = "Drag and drop PDF or Image here<br>or click to browse local files";
        }
    }

    // Display parsed results
    function displayResults(data) {
        pipelineCard.style.display = "none";
        resultsCard.style.display = "flex";

        // Reset instructions paragraph for next upload
        const uploadInstruction = document.getElementById("upload-instruction");
        if (uploadInstruction) {
            uploadInstruction.innerHTML = "Drag and drop PDF or Image here<br>or click to browse local files";
        }

        // Count symbols by class
        let countBallValves = 0;
        let countGlobeValves = 0;
        let countReducers = 0;

        const page1 = data.pages[0];
        page1.detections.forEach(det => {
            const name = det.class_name.toLowerCase().replace("_", "").replace(" ", "");
            if (name.includes("ball")) countBallValves++;
            else if (name.includes("globe")) countGlobeValves++;
            else if (name.includes("reducer")) countReducers++;
        });

        // Update stats
        document.getElementById("count-ball").textContent = countBallValves;
        document.getElementById("count-globe").textContent = countGlobeValves;
        document.getElementById("count-reducer").textContent = countReducers;

        // Fill metric values
        document.getElementById("val-num-tiles").textContent = data.metrics.num_tiles;

        // Dynamically change label for Rendering vs Image Load
        const pdfTimeLabel = document.querySelector(".metrics-table .metric-row:nth-child(2) span:first-child");
        if (data.filename.toLowerCase().endsWith(".pdf")) {
            if (pdfTimeLabel) pdfTimeLabel.textContent = "PDF Rendering";
        } else {
            if (pdfTimeLabel) pdfTimeLabel.textContent = "Image Loading";
        }

        document.getElementById("val-pdf-time").textContent = `${data.metrics.pdf_conversion_time_seconds.toFixed(2)}s`;
        document.getElementById("val-tile-time").textContent = `${data.metrics.tile_generation_time_seconds.toFixed(2)}s`;
        document.getElementById("val-inference-time").textContent = `${data.metrics.yolo_inference_time_seconds.toFixed(2)}s`;
        const mergeTime = data.metrics.merge_time_seconds;
        document.getElementById("val-merge-time").textContent = mergeTime < 0.001 
            ? `${mergeTime.toFixed(6)}s` 
            : `${mergeTime.toFixed(3)}s`;
        document.getElementById("val-total-time").textContent = `${data.metrics.total_processing_time_seconds.toFixed(2)}s`;

        // Load the annotated drawing image
        drawingImage.src = page1.annotated_image_url;
        drawingImage.style.display = "block";

        // Reset scale and center image once it's loaded
        drawingImage.onload = () => {
            const containerWidth = viewerPane.clientWidth;
            const containerHeight = viewerPane.clientHeight;
            const imgWidth = drawingImage.naturalWidth;
            const imgHeight = drawingImage.naturalHeight;

            if (imgWidth && imgHeight) {
                const scaleX = (containerWidth * 0.95) / imgWidth;
                const scaleY = (containerHeight * 0.95) / imgHeight;
                scale = Math.min(scaleX, scaleY, 1.5);

                pointX = (containerWidth - imgWidth * scale) / 2;
                pointY = (containerHeight - imgHeight * scale) / 2;
                updateTransform();
            }
        };

        // Strip extension from filename for downlaod suggestions
        const baseName = data.filename.replace(/\.[^/.]+$/, "");

        // Setup download button
        const downloadBtn = document.getElementById("download-btn");
        downloadBtn.href = page1.annotated_image_url;
        downloadBtn.download = `${baseName}_page_1_annotated.png`;

        // Setup JSON download button
        const downloadJsonBtn = document.getElementById("download-json-btn");
        const jsonContent = JSON.stringify(data, null, 2);
        const blob = new Blob([jsonContent], { type: "application/json" });
        jsonObjectURL = URL.createObjectURL(blob);
        downloadJsonBtn.href = jsonObjectURL;
        downloadJsonBtn.download = `${baseName}_detections.json`;
    }

    // Pan & Zoom Controls inside visualizer canvas
    function resetViewer() {
        scale = 1;
        pointX = 0;
        pointY = 0;
        isDragging = false;
        drawingImage.onload = null; // Clean up load handler
        drawingImage.src = "";
        drawingImage.style.display = "none";
        if (jsonObjectURL) {
            URL.revokeObjectURL(jsonObjectURL);
            jsonObjectURL = null;
        }
        updateTransform();
    }

    function updateTransform() {
        drawingImage.style.transform = `translate(${pointX}px, ${pointY}px) scale(${scale})`;
    }

    viewerPane.addEventListener("mousedown", (e) => {
        if (!drawingImage.src) return;
        e.preventDefault();
        isDragging = true;
        start = { x: e.clientX - pointX, y: e.clientY - pointY };
        viewerPane.style.cursor = "grabbing";
    });

    viewerPane.addEventListener("mousemove", (e) => {
        if (!isDragging) return;
        pointX = e.clientX - start.x;
        pointY = e.clientY - start.y;
        updateTransform();
    });

    window.addEventListener("mouseup", () => {
        if (isDragging) {
            isDragging = false;
            viewerPane.style.cursor = "grab";
        }
    });

    viewerPane.addEventListener("wheel", (e) => {
        if (!drawingImage.src) return;
        e.preventDefault();

        const rect = viewerPane.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;

        const wheel = e.deltaY < 0 ? 1 : -1;
        const zoomFactor = wheel > 0 ? 1.15 : 1 / 1.15;

        const targetScale = scale * zoomFactor;

        if (targetScale >= 0.05 && targetScale <= 30) {
            // Apply scale translation centered on the mouse pointer
            pointX = mouseX - (mouseX - pointX) * zoomFactor;
            pointY = mouseY - (mouseY - pointY) * zoomFactor;
            scale = targetScale;
            updateTransform();
        }
    });

    // Control Buttons binding (centering zoom inside the viewport center)
    document.getElementById("zoom-in").addEventListener("click", () => {
        if (!drawingImage.src) return;
        const containerWidth = viewerPane.clientWidth;
        const containerHeight = viewerPane.clientHeight;
        const centerX = containerWidth / 2;
        const centerY = containerHeight / 2;

        const zoomFactor = 1.3;
        const targetScale = scale * zoomFactor;
        if (targetScale <= 30) {
            pointX = centerX - (centerX - pointX) * zoomFactor;
            pointY = centerY - (centerY - pointY) * zoomFactor;
            scale = targetScale;
            updateTransform();
        }
    });

    document.getElementById("zoom-out").addEventListener("click", () => {
        if (!drawingImage.src) return;
        const containerWidth = viewerPane.clientWidth;
        const containerHeight = viewerPane.clientHeight;
        const centerX = containerWidth / 2;
        const centerY = containerHeight / 2;

        const zoomFactor = 1 / 1.3;
        const targetScale = scale * zoomFactor;
        if (targetScale >= 0.05) {
            pointX = centerX - (centerX - pointX) * zoomFactor;
            pointY = centerY - (centerY - pointY) * zoomFactor;
            scale = targetScale;
            updateTransform();
        }
    });

    document.getElementById("zoom-reset").addEventListener("click", () => {
        if (!drawingImage.src) return;
        const containerWidth = viewerPane.clientWidth;
        const containerHeight = viewerPane.clientHeight;
        const imgWidth = drawingImage.naturalWidth;
        const imgHeight = drawingImage.naturalHeight;

        if (imgWidth && imgHeight) {
            const scaleX = (containerWidth * 0.95) / imgWidth;
            const scaleY = (containerHeight * 0.95) / imgHeight;
            scale = Math.min(scaleX, scaleY, 1.5);

            pointX = (containerWidth - imgWidth * scale) / 2;
            pointY = (containerHeight - imgHeight * scale) / 2;
            updateTransform();
        }
    });
});
