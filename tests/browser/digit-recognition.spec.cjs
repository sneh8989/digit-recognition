
const { test, expect } = require("@playwright/test");


async function drawDigit(page) {
    const canvas = page.locator("#drawing-canvas");
    const box = await canvas.boundingBox();

    if (!box) {
        throw new Error("Drawing canvas is unavailable.");
    }

    await page.mouse.move(
        box.x + box.width * 0.25,
        box.y + box.height * 0.25
    );

    await page.mouse.down();

    await page.mouse.move(
        box.x + box.width * 0.75,
        box.y + box.height * 0.25,
        { steps: 12 }
    );

    await page.mouse.move(
        box.x + box.width * 0.40,
        box.y + box.height * 0.80,
        { steps: 16 }
    );

    await page.mouse.up();
}


async function makeImage(
    page,
    { dark = false, blank = false } = {}
) {
    const dataUrl = await page.evaluate(
        ({ dark, blank }) => {
            const canvas =
                document.createElement("canvas");

            canvas.width = 160;
            canvas.height = 160;

            const ctx = canvas.getContext("2d");

            ctx.fillStyle = dark
                ? "#000000"
                : "#ffffff";

            ctx.fillRect(0, 0, 160, 160);

            if (!blank) {
                ctx.strokeStyle = dark
                    ? "#ffffff"
                    : "#000000";

                ctx.lineWidth = 14;
                ctx.lineCap = "round";

                ctx.beginPath();
                ctx.moveTo(40, 35);
                ctx.lineTo(120, 35);
                ctx.lineTo(65, 130);
                ctx.stroke();
            }

            return canvas.toDataURL("image/png");
        },
        { dark, blank }
    );

    return Buffer.from(
        dataUrl.split(",")[1],
        "base64"
    );
}


async function uploadImage(
    page,
    options = {}
) {
    const image = await makeImage(page, options);

    await page.locator("#image-input").setInputFiles({
        name: "test-digit.png",
        mimeType: "image/png",
        buffer: image
    });
}


test.beforeEach(async ({ page }) => {
    await page.goto("/ui/");

    await expect(
        page.locator("#api-status-text")
    ).toHaveText("API ready");
});


test("loads application and model metrics", async ({ page }) => {
    await expect(page.locator("h1"))
        .toHaveText("Digit Recognition");

    await expect(page.locator("#model-name"))
        .toHaveText("SVM");

    await expect(page.locator("#model-accuracy"))
        .toHaveText("97.50%");

    await expect(page.locator("#model-f1"))
        .toHaveText("97.48%");
});


test("blank canvas disables prediction", async ({ page }) => {
    await expect(page.locator("#predict-btn"))
        .toBeDisabled();
});


test("drawing produces a valid 64-feature preview", async ({ page }) => {
    await drawDigit(page);

    await expect(page.locator("#predict-btn"))
        .toBeEnabled();

    const pixels = await page.evaluate(
        () => currentPixels
    );

    expect(pixels).toHaveLength(64);

    expect(
        pixels.every(value =>
            Number.isFinite(value) &&
            value >= 0 &&
            value <= 16
        )
    ).toBe(true);

    expect(pixels.some(value => value > 0))
        .toBe(true);
});


test("drawing sends a real prediction request", async ({ page }) => {
    await drawDigit(page);

    const responsePromise = page.waitForResponse(
        response =>
            response.url().endsWith("/predict") &&
            response.request().method() === "POST"
    );

    await page.locator("#predict-btn").click();

    const response = await responsePromise;

    expect(response.status()).toBe(200);

    const payload =
        response.request().postDataJSON();

    expect(payload.pixels).toHaveLength(64);

    const result = await response.json();

    expect(result.predicted_digit)
        .toBeGreaterThanOrEqual(0);

    expect(result.predicted_digit)
        .toBeLessThanOrEqual(9);

    await expect(page.locator("#prediction-result"))
        .toHaveText(String(result.predicted_digit));

    await expect(page.locator("#prediction-status"))
        .toHaveText("Prediction completed");
});


test("clear canvas resets the application", async ({ page }) => {
    await drawDigit(page);

    await page.locator("#clear-btn").click();

    await expect(page.locator("#predict-btn"))
        .toBeDisabled();

    await expect(page.locator("#prediction-result"))
        .toHaveText("—");

    const pixels = await page.evaluate(
        () => currentPixels
    );

    expect(pixels).toBeNull();
});


test("uploads and predicts a light-background image", async ({ page }) => {
    await uploadImage(page);

    await expect(page.locator("#message"))
        .toContainText("preprocessed successfully");

    await expect(page.locator("#predict-btn"))
        .toBeEnabled();

    await page.locator("#predict-btn").click();

    await expect(page.locator("#prediction-result"))
        .toHaveText(/^[0-9]$/);
});


test("supports a dark-background image", async ({ page }) => {
    await uploadImage(page, { dark: true });

    await expect(page.locator("#predict-btn"))
        .toBeEnabled();

    const color = await page.evaluate(
        () => drawingColor
    );

    expect(color).toBe("#ffffff");

    await page.locator("#predict-btn").click();

    await expect(page.locator("#prediction-result"))
        .toHaveText(/^[0-9]$/);
});


test("rejects blank uploaded images", async ({ page }) => {
    await uploadImage(page, { blank: true });

    await expect(page.locator("#message"))
        .toContainText("No visible digit");

    await expect(page.locator("#predict-btn"))
        .toBeDisabled();
});


test("invalid upload preserves previous valid input", async ({ page }) => {
    await drawDigit(page);

    const original = await page.evaluate(
        () => currentPixels.slice()
    );

    await uploadImage(page, { blank: true });

    await expect(page.locator("#message"))
        .toContainText("No visible digit");

    await expect(page.locator("#predict-btn"))
        .toBeEnabled();

    const recovered = await page.evaluate(
        () => currentPixels
    );

    expect(recovered).toEqual(original);
});


test("rejects unsupported file formats", async ({ page }) => {
    await page.locator("#image-input").setInputFiles({
        name: "invalid.txt",
        mimeType: "text/plain",
        buffer: Buffer.from("Not an image")
    });

    await expect(page.locator("#message"))
        .toContainText("PNG, JPEG or WebP");

    await expect(page.locator("#predict-btn"))
        .toBeDisabled();
});


test("rejects images larger than 5 MB", async ({ page }) => {
    await page.locator("#image-input").setInputFiles({
        name: "large.png",
        mimeType: "image/png",
        buffer: Buffer.alloc(5 * 1024 * 1024 + 1)
    });

    await expect(page.locator("#message"))
        .toContainText("must not exceed 5 MB");
});


test("handles inference service failure", async ({ page }) => {
    await drawDigit(page);

    await page.route("**/predict", async route => {
        await route.fulfill({
            status: 503,
            contentType: "application/json",
            body: JSON.stringify({
                error: {
                    code: "MODEL_UNAVAILABLE",
                    message: "Inference service not ready"
                }
            })
        });
    });

    await page.locator("#predict-btn").click();

    await expect(page.locator("#prediction-status"))
        .toHaveText("Prediction failed");

    await expect(page.locator("#message"))
        .toContainText("Inference service not ready");

    await expect(page.locator("#api-status-text"))
        .toHaveText("API unavailable");

    await expect(page.locator("#predict-btn"))
        .toBeDisabled();
});


test("supports a mobile viewport without horizontal overflow", async ({ page }) => {
    await page.setViewportSize({
        width: 390,
        height: 844
    });

    await expect(page.locator("#drawing-canvas"))
        .toBeVisible();

    const overflow = await page.evaluate(() => {
        return document.documentElement.scrollWidth >
            window.innerWidth;
    });

    expect(overflow).toBe(false);
});


test("application runs without uncaught JavaScript errors", async ({ page }) => {
    const errors = [];

    page.on("pageerror", error => {
        errors.push(error.message);
    });

    await page.reload();

    await expect(page.locator("#api-status-text"))
        .toHaveText("API ready");

    await drawDigit(page);

    await page.locator("#predict-btn").click();

    await expect(page.locator("#prediction-result"))
        .toHaveText(/^[0-9]$/);

    expect(errors).toEqual([]);
});
