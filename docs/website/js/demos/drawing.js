// The drawing pad of the digits demo: a canvas to draw on with a mouse, a finger or a pen, and
// its drawing as MNIST's digits were made: the digit scaled to fit 20 x 20 pixels, then put in
// a 28 x 28 picture so that its centre of mass is in the middle.

import { PIXELS, SIZE } from "./networks.js";

const PAD = 280;

/**
 * Makes a drawing pad in a canvas, which it sizes. `changed()` is called while one draws (once
 * a frame at most) and when a stroke ends. Returns { clear(), pixels() }: pixels() gives the
 * 784 pixels from 0 to 1, or null while the pad is empty.
 */
export function drawingPad(canvas, changed) {
    canvas.width = PAD;
    canvas.height = PAD;
    const context = canvas.getContext("2d", { "willReadFrequently": true });
    let last = null;
    let pending = false;

    function clear() {
        context.fillStyle = "#000";
        context.fillRect(0, 0, PAD, PAD);
    }

    const point = (event) => {
        const box = canvas.getBoundingClientRect();
        return [(event.clientX - box.left) * PAD / box.width, (event.clientY - box.top) * PAD / box.height];
    };

    function line(to) {
        context.strokeStyle = "#fff";
        context.lineWidth = 20;
        context.lineCap = "round";
        context.lineJoin = "round";
        context.beginPath();
        context.moveTo(...(last ?? to));
        context.lineTo(...to);
        context.stroke();
        last = to;
        if (!pending) {
            pending = true;
            requestAnimationFrame(() => {
                pending = false;
                changed();
            });
        }
    }

    canvas.addEventListener("pointerdown", (event) => {
        canvas.setPointerCapture(event.pointerId);
        last = null;
        line(point(event));
    });
    canvas.addEventListener("pointermove", (event) => {
        if (canvas.hasPointerCapture(event.pointerId)) {
            line(point(event));
        }
    });
    const end = () => {
        last = null;
        changed();
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    clear();
    return { clear, "pixels": () => digitOf(context) };
}

// The drawing as a 28 x 28 picture of MNIST's kind, or null if nothing is drawn.
function digitOf(context) {
    const { data } = context.getImageData(0, 0, PAD, PAD);
    let [left, top, right, bottom] = [PAD, PAD, -1, -1];
    for (let y = 0; y < PAD; y++) {
        for (let x = 0; x < PAD; x++) {
            if (data[4 * (y * PAD + x)] > 0) {
                [left, top, right, bottom] = [Math.min(left, x), Math.min(top, y), Math.max(right, x), Math.max(bottom, y)];
            }
        }
    }
    if (right < 0) {
        return null;
    }
    // The digit, scaled so that its longer side is 20 pixels.
    const width = right - left + 1;
    const height = bottom - top + 1;
    const scale = 20 / Math.max(width, height);
    const [smallWidth, smallHeight] = [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
    // A canvas of the page, since Playwright's WebKit on Windows has no OffscreenCanvas.
    const canvas = Object.assign(document.createElement("canvas"), { "width": smallWidth, "height": smallHeight });
    const small = canvas.getContext("2d", { "willReadFrequently": true });
    small.imageSmoothingQuality = "high";
    small.drawImage(context.canvas, left, top, width, height, 0, 0, smallWidth, smallHeight);
    const pixels = small.getImageData(0, 0, smallWidth, smallHeight).data;
    // Its centre of mass goes to the middle of the 28 x 28 picture.
    let [mass, sumX, sumY] = [0, 0, 0];
    for (let y = 0; y < smallHeight; y++) {
        for (let x = 0; x < smallWidth; x++) {
            const value = pixels[4 * (y * smallWidth + x)];
            [mass, sumX, sumY] = [mass + value, sumX + value * x, sumY + value * y];
        }
    }
    const offsetX = Math.round(SIZE / 2 - (sumX / mass + 0.5));
    const offsetY = Math.round(SIZE / 2 - (sumY / mass + 0.5));
    const digit = new Float32Array(PIXELS);
    for (let y = 0; y < smallHeight; y++) {
        for (let x = 0; x < smallWidth; x++) {
            const [toX, toY] = [x + offsetX, y + offsetY];
            if (toX >= 0 && toX < SIZE && toY >= 0 && toY < SIZE) {
                digit[toY * SIZE + toX] = pixels[4 * (y * smallWidth + x)] / 255;
            }
        }
    }
    return digit;
}
