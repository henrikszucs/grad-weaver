// The digits demo: draw a digit, and a network trained on MNIST reads it as you draw.

import { classifierDemo } from "./classifier.js";
import { drawingPad } from "./drawing.js";
import { paint, pictureCanvas } from "./pictures.js";

export function mount(body) {
    return classifierDemo(body, {
        "name": "mnist",
        "kind": "10,000 handwritten digits of MNIST",
        "ready": (trial, predict) => {
            trial.innerHTML = `<h2 class="h6">Draw a digit</h2>
                <canvas class="demo-pad" aria-label="Drawing pad: draw a digit from 0 to 9"></canvas>
                <nav class="demo-under">
                    <button class="border" data-clear><i>ink_eraser</i><span>Clear</span></button>
                    <div class="max"></div>
                    <span class="small-text">What the network sees:</span>
                </nav>`;
            const seen = pictureCanvas("demo-picture small");
            trial.querySelector(".demo-under").append(seen);
            const pad = drawingPad(trial.querySelector(".demo-pad"), () => {
                const pixels = pad.pixels();
                paint(seen, pixels ?? new Float32Array(784), 0, 0, 1);
                predict(pixels);
            });
            trial.querySelector("[data-clear]").addEventListener("click", () => {
                pad.clear();
                paint(seen, new Float32Array(784), 0, 0, 1);
                predict(null);
            });
            paint(seen, new Float32Array(784), 0, 0, 1);
        }
    });
}
