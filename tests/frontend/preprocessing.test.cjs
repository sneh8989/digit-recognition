
"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");

require("../../frontend/preprocessing.js");

const { preprocessImageData } = globalThis.DigitPreprocessing;

function makeImage({
    width = 100,
    height = 100,
    background = 255,
    foreground = 0,
    offsetX = 0,
    offsetY = 0,
    blank = false
} = {}) {
    const data = new Uint8ClampedArray(width * height * 4);

    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const horizontal =
                x >= 30 + offsetX &&
                x < 70 + offsetX &&
                y >= 20 + offsetY &&
                y < 30 + offsetY;

            const vertical =
                x >= 55 + offsetX &&
                x < 65 + offsetX &&
                y >= 20 + offsetY &&
                y < 80 + offsetY;

            const value =
                !blank && (horizontal || vertical)
                    ? foreground
                    : background;

            const index = (y * width + x) * 4;

            data[index] = value;
            data[index + 1] = value;
            data[index + 2] = value;
            data[index + 3] = 255;
        }
    }

    return { width, height, data };
}

test("produces exactly 64 features", () => {
    const pixels = preprocessImageData(makeImage());
    assert.equal(pixels.length, 64);
});

test("produces finite integer pixels", () => {
    const pixels = preprocessImageData(makeImage());

    assert.ok(
        pixels.every(value =>
            Number.isFinite(value) &&
            Number.isInteger(value)
        )
    );
});

test("keeps pixels between zero and sixteen", () => {
    const pixels = preprocessImageData(makeImage());

    assert.ok(
        pixels.every(value => value >= 0 && value <= 16)
    );
});

test("preserves visible foreground", () => {
    const pixels = preprocessImageData(makeImage());

    assert.ok(pixels.some(value => value > 0));
    assert.equal(Math.max(...pixels), 16);
});

test("supports both background polarities", () => {
    const normal = preprocessImageData(makeImage());

    const inverted = preprocessImageData(
        makeImage({
            background: 0,
            foreground: 255
        })
    );

    assert.deepEqual(normal, inverted);
});

test("supports translated digit positions", () => {
    const normal = preprocessImageData(makeImage());

    const shifted = preprocessImageData(
        makeImage({
            offsetX: 10,
            offsetY: 5
        })
    );

    assert.deepEqual(normal, shifted);
});

test("rejects a blank white image", () => {
    assert.throws(() => {
        preprocessImageData(
            makeImage({ blank: true })
        );
    }, /No visible digit/);
});

test("rejects a blank black image", () => {
    assert.throws(() => {
        preprocessImageData(
            makeImage({
                background: 0,
                blank: true
            })
        );
    }, /No visible digit/);
});

test("rejects null image data", () => {
    assert.throws(() => {
        preprocessImageData(null);
    }, /Invalid image data/);
});

test("rejects invalid image dimensions", () => {
    assert.throws(() => {
        preprocessImageData({
            width: 0,
            height: 100,
            data: new Uint8ClampedArray(0)
        });
    }, /Invalid image data/);
});

test("rejects incorrect image buffer length", () => {
    assert.throws(() => {
        preprocessImageData({
            width: 100,
            height: 100,
            data: new Uint8ClampedArray(10)
        });
    }, /Invalid image data/);
});

test("preprocessing does not modify original image data", () => {
    const image = makeImage();
    const original = image.data.slice();

    preprocessImageData(image);

    assert.deepEqual(image.data, original);
});

test("preprocessing is deterministic", () => {
    const image = makeImage();

    assert.deepEqual(
        preprocessImageData(image),
        preprocessImageData(image)
    );
});
