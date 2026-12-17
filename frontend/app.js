
"use strict";

const canvas = document.getElementById("drawing-canvas");
const ctx = canvas.getContext("2d", {
    willReadFrequently: true
});

const previewCanvas = document.getElementById("preview-canvas");
const previewCtx = previewCanvas.getContext("2d");

const clearBtn = document.getElementById("clear-btn");
const uploadBtn = document.getElementById("upload-btn");
const imageInput = document.getElementById("image-input");
const predictBtn = document.getElementById("predict-btn");

const predictionResult = document.getElementById("prediction-result");
const predictionStatus = document.getElementById("prediction-status");
const message = document.getElementById("message");

const MAX_FILE_SIZE = 5 * 1024 * 1024;
const MAX_IMAGE_DIMENSION = 4096;

const ALLOWED_TYPES = new Set([
    "image/png",
    "image/jpeg",
    "image/webp"
]);

const apiStatus = document.getElementById("api-status");
const apiStatusText = document.getElementById("api-status-text");

const modelName = document.getElementById("model-name");
const modelAccuracy = document.getElementById("model-accuracy");
const modelF1 = document.getElementById("model-f1");

let activePointer = null;
let lastPoint = null;
let hasInput = false;
let uploadVersion = 0;
let currentPixels = null;

const API_BASE = window.location.origin;
const REQUEST_TIMEOUT = 10000;

let apiReady = false;
let isPredicting = false;
let predictionVersion = 0;
let checkingApi = false;

let isLoadingImage = false;
let drawingColor = "#000000";

function showMessage(text = "", type = "") {
    message.textContent = text;
    message.className = type;
}

function updatePredictButton() {
    predictBtn.disabled =
        !apiReady ||
        currentPixels === null ||
        activePointer !== null ||
        isPredicting ||
        isLoadingImage;

    predictBtn.textContent = isPredicting
        ? "Predicting..."
        : isLoadingImage
            ? "Loading image..."
            : "Predict digit";
}

function resetPrediction() {
    predictionVersion += 1;

    isPredicting = false;
    currentPixels = null;

    predictionResult.textContent = "—";
    predictionStatus.textContent = "Waiting for prediction";

    previewCtx.fillStyle = "#000000";
    previewCtx.fillRect(0, 0, 8, 8);

    updatePredictButton();
}

function updatePreview() {
    try {
        const imageData = ctx.getImageData(
            0,
            0,
            canvas.width,
            canvas.height
        );

        currentPixels =
            DigitPreprocessing.preprocessImageData(imageData);

        DigitPreprocessing.renderPreview(
            previewCanvas,
            currentPixels
        );

        hasInput = true;

        return true;

    } catch (error) {
        currentPixels = null;
        hasInput = false;

        previewCtx.fillStyle = "#000000";
        previewCtx.fillRect(0, 0, 8, 8);

        showMessage(error.message, "error");

        return false;

    } finally {
        updatePredictButton();
    }
}

function fillBackground() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function clearCanvas() {
    uploadVersion += 1;

    if (
        activePointer !== null &&
        canvas.hasPointerCapture(activePointer)
    ) {
        const pointer = activePointer;

        activePointer = null;
        canvas.releasePointerCapture(pointer);
    }

    activePointer = null;
    lastPoint = null;
    hasInput = false;
    isLoadingImage = false;
    drawingColor = "#000000";

    fillBackground();
    resetPrediction();

    imageInput.value = "";

    showMessage("Canvas cleared.");
}

function getCanvasPosition(event) {
    const rect = canvas.getBoundingClientRect();

    return {
        x: (event.clientX - rect.left)
            * canvas.width / rect.width,

        y: (event.clientY - rect.top)
            * canvas.height / rect.height
    };
}

function drawLine(start, end) {
    ctx.strokeStyle = drawingColor;
    ctx.fillStyle = drawingColor;
    ctx.lineWidth = 20;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
    ctx.stroke();

    if (start.x === end.x && start.y === end.y) {
        ctx.beginPath();
        ctx.arc(end.x, end.y, 10, 0, Math.PI * 2);
        ctx.fill();
    }
}

function startDrawing(event) {
    if (activePointer !== null) {
        return;
    }

    if (event.pointerType === "mouse" && event.button !== 0) {
        return;
    }

    event.preventDefault();

    uploadVersion += 1;
    isLoadingImage = false;
    activePointer = event.pointerId;

    canvas.setPointerCapture(event.pointerId);

    lastPoint = getCanvasPosition(event);

    drawLine(lastPoint, lastPoint);

    hasInput = true;

    resetPrediction();
    showMessage();
}

function continueDrawing(event) {
    if (event.pointerId !== activePointer || lastPoint === null) {
        return;
    }

    event.preventDefault();

    const point = getCanvasPosition(event);

    drawLine(lastPoint, point);

    lastPoint = point;
}

function stopDrawing(event) {
    if (event.pointerId !== activePointer) {
        return;
    }

    activePointer = null;
    lastPoint = null;

    if (canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
    }

    if (updatePreview()) {
        showMessage("Digit ready for prediction.", "success");
    }
}


async function loadImage(file) {
    if (!file) {
        return;
    }

    if (activePointer !== null) {
        showMessage(
            "Finish drawing before uploading an image.",
            "error"
        );
        return;
    }

    if (!ALLOWED_TYPES.has(file.type)) {
        showMessage(
            "Please upload a PNG, JPEG or WebP image.",
            "error"
        );
        return;
    }

    if (file.size === 0) {
        showMessage("The selected image is empty.", "error");
        return;
    }

    if (file.size > MAX_FILE_SIZE) {
        showMessage(
            "Image size must not exceed 5 MB.",
            "error"
        );
        return;
    }

    const version = ++uploadVersion;

    isLoadingImage = true;

    resetPrediction();

    showMessage("Loading image...");

    let objectUrl = null;

    try {
        objectUrl = URL.createObjectURL(file);

        const image = new Image();

        image.src = objectUrl;

        await image.decode();

        if (version !== uploadVersion) {
            return;
        }

        if (
            image.naturalWidth > MAX_IMAGE_DIMENSION ||
            image.naturalHeight > MAX_IMAGE_DIMENSION ||
            image.naturalWidth <= 0 ||
            image.naturalHeight <= 0
        ) {
            throw new Error(
                "Image dimensions must be between 1 and 4096 pixels."
            );
        }

        const scale = Math.min(
            canvas.width / image.naturalWidth,
            canvas.height / image.naturalHeight
        );

        const width = Math.max(
            1,
            Math.round(image.naturalWidth * scale)
        );

        const height = Math.max(
            1,
            Math.round(image.naturalHeight * scale)
        );

        const x = Math.round(
            (canvas.width - width) / 2
        );

        const y = Math.round(
            (canvas.height - height) / 2
        );

        const temporaryCanvas =
            document.createElement("canvas");

        temporaryCanvas.width = width;
        temporaryCanvas.height = height;

        const temporaryContext =
            temporaryCanvas.getContext("2d");

        temporaryContext.fillStyle = "#ffffff";

        temporaryContext.fillRect(
            0, 0, width, height
        );

        temporaryContext.drawImage(
            image, 0, 0, width, height
        );

        const background = Math.round(
            DigitPreprocessing.estimateBackground(
                temporaryContext.getImageData(
                    0, 0, width, height
                )
            )
        );

        // Prepare the new image without changing existing input.
        const preparedCanvas =
            document.createElement("canvas");

        preparedCanvas.width = canvas.width;
        preparedCanvas.height = canvas.height;

        const preparedContext =
            preparedCanvas.getContext("2d");

        preparedContext.fillStyle =
            `rgb(${background}, ${background}, ${background})`;

        preparedContext.fillRect(
            0, 0, canvas.width, canvas.height
        );

        preparedContext.drawImage(
            temporaryCanvas, x, y
        );

        // Validate before replacing the user's previous drawing.
        const pixels =
            DigitPreprocessing.preprocessImageData(
                preparedContext.getImageData(
                    0, 0, canvas.width, canvas.height
                )
            );

        if (version !== uploadVersion) {
            return;
        }

        ctx.drawImage(preparedCanvas, 0, 0);

        drawingColor = background >= 128
            ? "#000000"
            : "#ffffff";

        activePointer = null;
        lastPoint = null;
        hasInput = true;

        currentPixels = pixels;

        DigitPreprocessing.renderPreview(
            previewCanvas,
            currentPixels
        );

        showMessage(
            "Image uploaded and preprocessed successfully.",
            "success"
        );

    } catch (error) {
        if (version === uploadVersion) {
            // Recover the previous valid canvas input.
            updatePreview();

            showMessage(
                error.message || "Unable to load image.",
                "error"
            );
        }

    } finally {
        if (objectUrl !== null) {
            URL.revokeObjectURL(objectUrl);
        }

        if (version === uploadVersion) {
            isLoadingImage = false;
            updatePredictButton();
        }
    }
}

canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", continueDrawing);
canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
canvas.addEventListener("lostpointercapture", stopDrawing);

clearBtn.addEventListener("click", clearCanvas);
predictBtn.addEventListener("click", predictDigit);

uploadBtn.addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", async () => {
    const file = imageInput.files[0];

    imageInput.value = "";

    await loadImage(file);
});


async function requestJson(endpoint, options = {}) {
    const controller = new AbortController();

    const timeout = setTimeout(
        () => controller.abort(),
        REQUEST_TIMEOUT
    );

    try {
        const response = await fetch(
            `${API_BASE}${endpoint}`,
            {
                ...options,
                signal: controller.signal,
                cache: "no-store"
            }
        );

        const data = await response.json().catch(() => null);

        if (!response.ok) {
            const error = new Error(
                data?.error?.message ||
                `Request failed with status ${response.status}.`
            );

            error.status = response.status;

            throw error;
        }

        if (data === null) {
            throw new Error("Invalid server response.");
        }

        return data;

    } catch (error) {
        if (error.name === "AbortError") {
            throw new Error("Request timed out. Please try again.");
        }

        throw error;

    } finally {
        clearTimeout(timeout);
    }
}


function setApiReady(ready) {
    apiReady = ready;

    apiStatus.classList.toggle("online", ready);
    apiStatus.classList.toggle("offline", !ready);

    apiStatusText.textContent = ready
        ? "API ready"
        : "API unavailable";

    updatePredictButton();
}


async function refreshApiStatus() {
    if (checkingApi) {
        return;
    }

    checkingApi = true;

    try {
        const readiness = await requestJson("/ready");

        setApiReady(
            readiness.status === "ready" &&
            readiness.model_loaded === true
        );

    } catch {
        setApiReady(false);
    }

    try {
        const info = await requestJson("/model-info");

        modelName.textContent = info.model
            .replace(/_/g, " ")
            .toUpperCase();

        modelAccuracy.textContent =
            `${(info.accuracy * 100).toFixed(2)}%`;

        modelF1.textContent =
            `${(info.macro_f1 * 100).toFixed(2)}%`;

    } catch {
        modelName.textContent = "Unavailable";
        modelAccuracy.textContent = "—";
        modelF1.textContent = "—";

    } finally {
        checkingApi = false;
    }
}


async function predictDigit() {
    if (!apiReady) {
        showMessage(
            "The inference service is unavailable.",
            "error"
        );
        return;
    }

    if (
        isPredicting ||
        isLoadingImage ||
        activePointer !== null ||
        currentPixels === null
    ) {
        return;
    }

    if (!updatePreview()) {
        return;
    }

    const version = ++predictionVersion;
    const pixels = [...currentPixels];

    isPredicting = true;

    predictionResult.textContent = "—";
    predictionStatus.textContent = "Running inference...";

    showMessage("Sending preprocessed digit to the model.");

    updatePredictButton();

    try {
        const result = await requestJson(
            "/predict",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    pixels: pixels
                })
            }
        );

        // Ignore outdated responses.
        if (version !== predictionVersion) {
            return;
        }

        const digit = result.predicted_digit;

        if (
            !Number.isInteger(digit) ||
            digit < 0 ||
            digit > 9
        ) {
            throw new Error(
                "Unexpected prediction response."
            );
        }

        predictionResult.textContent = String(digit);

        predictionStatus.textContent =
            "Prediction completed";

        showMessage(
            `The model predicts digit ${digit}.`,
            "success"
        );

    } catch (error) {
        if (version !== predictionVersion) {
            return;
        }

        predictionResult.textContent = "—";

        predictionStatus.textContent =
            "Prediction failed";

        showMessage(
            error.message || "Unable to complete prediction.",
            "error"
        );

        if (error.status === 503 || error.status === undefined) {
            setApiReady(false);
        }

    } finally {
        if (version === predictionVersion) {
            isPredicting = false;
            updatePredictButton();
        }
    }
}

function initialize() {
    fillBackground();
    resetPrediction();

    apiStatusText.textContent = "Checking API...";

    showMessage(
        "Draw or upload a digit to begin."
    );

    refreshApiStatus();

    // Periodically check readiness and model information.
    setInterval(refreshApiStatus, 15000);
}

initialize();
