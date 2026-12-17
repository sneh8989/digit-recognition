
"use strict";

(function (global) {
    const OUTPUT_SIZE = 8;
    const MAX_PIXEL_VALUE = 16;

    function grayscale(imageData) {
        const { data, width, height } = imageData;
        const values = new Float64Array(width * height);

        for (let i = 0; i < values.length; i++) {
            const offset = i * 4;
            const alpha = data[offset + 3] / 255;

            const luminance =
                0.299 * data[offset] +
                0.587 * data[offset + 1] +
                0.114 * data[offset + 2];

            // Composite transparent pixels onto white.
            values[i] = luminance * alpha + 255 * (1 - alpha);
        }

        return values;
    }

    function borderMedian(values, width, height) {
        const border = [];

        for (let x = 0; x < width; x++) {
            border.push(values[x]);

            if (height > 1) {
                border.push(values[(height - 1) * width + x]);
            }
        }

        for (let y = 1; y < height - 1; y++) {
            border.push(values[y * width]);

            if (width > 1) {
                border.push(values[y * width + width - 1]);
            }
        }

        border.sort((a, b) => a - b);

        const middle = Math.floor(border.length / 2);

        return border.length % 2
            ? border[middle]
            : (border[middle - 1] + border[middle]) / 2;
    }

    function estimateBackground(imageData) {
        return borderMedian(
            grayscale(imageData),
            imageData.width,
            imageData.height
        );
    }

    function extractForeground(values, background) {
        const foreground = new Float64Array(values.length);
        const lightBackground = background >= 128;

        let peak = 0;

        for (let i = 0; i < values.length; i++) {
            const intensity = lightBackground
                ? background - values[i]
                : values[i] - background;

            foreground[i] = Math.max(0, intensity);
            peak = Math.max(peak, foreground[i]);
        }

        if (peak < 25) {
            throw new Error(
                "No visible digit detected. Please draw or upload a digit."
            );
        }

        const threshold = Math.max(12, peak * 0.12);

        for (let i = 0; i < foreground.length; i++) {
            foreground[i] = foreground[i] >= threshold
                ? foreground[i] / peak
                : 0;
        }

        return foreground;
    }

    function findBounds(values, width, height) {
        let minX = width;
        let minY = height;
        let maxX = -1;
        let maxY = -1;
        let count = 0;

        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                if (values[y * width + x] <= 0) {
                    continue;
                }

                minX = Math.min(minX, x);
                minY = Math.min(minY, y);
                maxX = Math.max(maxX, x);
                maxY = Math.max(maxY, y);

                count++;
            }
        }

        const minimumCount = Math.max(
            4,
            Math.ceil(width * height * 0.0002)
        );

        if (count < minimumCount) {
            throw new Error(
                "Insufficient foreground. Please draw a clearer digit."
            );
        }

        return {
            minX,
            minY,
            maxX,
            maxY,
            width: maxX - minX + 1,
            height: maxY - minY + 1
        };
    }

    function resizeAndCenter(values, width, bounds) {
        const output = new Float64Array(
            OUTPUT_SIZE * OUTPUT_SIZE
        );

        const scale = OUTPUT_SIZE / Math.max(
            bounds.width,
            bounds.height
        );

        const cellSize = 1 / scale;

        const originX = bounds.minX -
            (OUTPUT_SIZE * cellSize - bounds.width) / 2;

        const originY = bounds.minY -
            (OUTPUT_SIZE * cellSize - bounds.height) / 2;

        // Area-weighted resampling preserves stroke information.
        for (let oy = 0; oy < OUTPUT_SIZE; oy++) {
            for (let ox = 0; ox < OUTPUT_SIZE; ox++) {
                const left = originX + ox * cellSize;
                const top = originY + oy * cellSize;

                const right = left + cellSize;
                const bottom = top + cellSize;

                let sum = 0;

                const startX = Math.max(
                    bounds.minX,
                    Math.floor(left)
                );

                const endX = Math.min(
                    bounds.maxX,
                    Math.ceil(right) - 1
                );

                const startY = Math.max(
                    bounds.minY,
                    Math.floor(top)
                );

                const endY = Math.min(
                    bounds.maxY,
                    Math.ceil(bottom) - 1
                );

                for (let y = startY; y <= endY; y++) {
                    for (let x = startX; x <= endX; x++) {
                        const overlapX = Math.max(
                            0,
                            Math.min(right, x + 1) -
                            Math.max(left, x)
                        );

                        const overlapY = Math.max(
                            0,
                            Math.min(bottom, y + 1) -
                            Math.max(top, y)
                        );

                        sum += values[y * width + x] *
                            overlapX * overlapY;
                    }
                }

                output[oy * OUTPUT_SIZE + ox] =
                    sum / (cellSize * cellSize);
            }
        }

        return output;
    }

    function normalizePixels(values) {
        const peak = Math.max(...values);

        if (!Number.isFinite(peak) || peak <= 0) {
            throw new Error("Unable to normalize the digit.");
        }

        return Array.from(values, value => {
            const normalized = Math.round(
                value / peak * MAX_PIXEL_VALUE
            );

            return Math.max(
                0,
                Math.min(MAX_PIXEL_VALUE, normalized)
            );
        });
    }

    function preprocessImageData(imageData) {
        if (
            !imageData ||
            !Number.isInteger(imageData.width) ||
            !Number.isInteger(imageData.height) ||
            imageData.width <= 0 ||
            imageData.height <= 0 ||
            !imageData.data ||
            imageData.data.length !==
                imageData.width * imageData.height * 4
        ) {
            throw new Error("Invalid image data.");
        }

        const { width, height } = imageData;

        const gray = grayscale(imageData);

        const background = borderMedian(
            gray,
            width,
            height
        );

        const foreground = extractForeground(
            gray,
            background
        );

        const bounds = findBounds(
            foreground,
            width,
            height
        );

        const resized = resizeAndCenter(
            foreground,
            width,
            bounds
        );

        return normalizePixels(resized);
    }

    function renderPreview(canvas, pixels) {
        if (
            pixels.length !== 64 ||
            !pixels.every(value =>
                Number.isFinite(value) &&
                value >= 0 &&
                value <= 16
            )
        ) {
            throw new Error("Invalid preview pixels.");
        }

        canvas.width = OUTPUT_SIZE;
        canvas.height = OUTPUT_SIZE;

        const context = canvas.getContext("2d");
        const image = context.createImageData(8, 8);

        pixels.forEach((pixel, index) => {
            const intensity = Math.round(pixel / 16 * 255);
            const offset = index * 4;

            image.data[offset] = intensity;
            image.data[offset + 1] = intensity;
            image.data[offset + 2] = intensity;
            image.data[offset + 3] = 255;
        });

        context.putImageData(image, 0, 0);
    }

    global.DigitPreprocessing = Object.freeze({
        preprocessImageData,
        estimateBackground,
        renderPreview
    });

})(globalThis);
