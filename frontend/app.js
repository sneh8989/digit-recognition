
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

let activePointer = null;
let lastPoint = null;
let hasInput = false;
let uploadVersion = 0;
let currentPixels = null;

function showMessage(text = "", type = "") {
    message.textContent = text;
    message.className = type;
}

function resetPrediction() {
    currentPixels = null;

    predictionResult.textContent = "—";
    predictionStatus.textContent = "Waiting for prediction";

    previewCtx.fillStyle = "#000000";
    previewCtx.fillRect(0, 0, 8, 8);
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
    }
}

function fillBackground() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function clearCanvas() {
    uploadVersion += 1;

    activePointer = null;
    lastPoint = null;
    hasInput = false;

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
    ctx.strokeStyle = "#000000";
    ctx.fillStyle = "#000000";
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

    const version = ++uploadVersion;

    if (!ALLOWED_TYPES.has(file.type)) {
        showMessage(
            "Please upload a PNG, JPEG or WebP image.",
            "error"
        );
        return;
    }

    if (file.size > MAX_FILE_SIZE) {
        showMessage(
            "Image size must not exceed 5 MB.",
            "error"
        );
        return;
    }

    const objectUrl = URL.createObjectURL(file);

    try {
        const image = new Image();

        image.src = objectUrl;

        await image.decode();

        if (version !== uploadVersion) {
            return;
        }

        if (
            image.naturalWidth > MAX_IMAGE_DIMENSION ||
            image.naturalHeight > MAX_IMAGE_DIMENSION ||
            image.naturalWidth === 0 ||
            image.naturalHeight === 0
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

        const x = (canvas.width - width) / 2;
        const y = (canvas.height - height) / 2;

        const temporaryCanvas = document.createElement("canvas");

        temporaryCanvas.width = width;
        temporaryCanvas.height = height;

        const temporaryContext = temporaryCanvas.getContext("2d");

        temporaryContext.fillStyle = "#ffffff";
        temporaryContext.fillRect(0, 0, width, height);

        temporaryContext.drawImage(image, 0, 0, width, height);

        const background = Math.round(
            DigitPreprocessing.estimateBackground(
                temporaryContext.getImageData(0, 0, width, height)
            )
        );

        ctx.fillStyle = `rgb(${background}, ${background}, ${background})`;

        ctx.fillRect(0, 0, canvas.width, canvas.height);

        ctx.drawImage(temporaryCanvas, x, y);

        activePointer = null;
        lastPoint = null;
        hasInput = true;

        resetPrediction();

        if (updatePreview()) {
            showMessage(
                "Image uploaded and preprocessed successfully.",
                "success"
            );
        }

    } catch (error) {
        if (version === uploadVersion) {
            showMessage(
                error.message || "Unable to load image.",
                "error"
            );
        }
    } finally {
        URL.revokeObjectURL(objectUrl);
    }
}

canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", continueDrawing);
canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
canvas.addEventListener("lostpointercapture", stopDrawing);

clearBtn.addEventListener("click", clearCanvas);

uploadBtn.addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", async () => {
    const file = imageInput.files[0];

    imageInput.value = "";

    await loadImage(file);
});

function initialize() {
    fillBackground();
    resetPrediction();

    predictBtn.disabled = true;

    showMessage(
        "Draw or upload a digit to generate its 8 × 8 preview."
    );
}

initialize();
