// The clothing demo: pick one of Fashion-MNIST's test photos, and see what the network thinks
// it is, next to what it really is.

import { escape } from "../pages.js";
import { classifierDemo } from "./classifier.js";
import { DATASETS, partOf } from "./data.js";
import { PIXELS } from "./networks.js";
import { paint, pictureCanvas } from "./pictures.js";

const SHOWN = 12;

export function mount(body) {
    const { classes } = DATASETS["fashion-mnist"];
    return classifierDemo(body, {
        "name": "fashion-mnist",
        "kind": "5,000 photos of Fashion-MNIST",
        "ready": async (trial, predict) => {
            trial.innerHTML = `<h2 class="h6">Pick a photo</h2>
                <div class="demo-photos" role="list"></div>
                <nav class="demo-under">
                    <button class="border" data-more><i>shuffle</i><span>Other photos</span></button>
                    <div class="max"></div>
                    <span class="small-text" data-truth></span>
                </nav>`;
            const test = await partOf("fashion-mnist", "test");
            const photos = trial.querySelector(".demo-photos");
            const truth = trial.querySelector("[data-truth]");

            function choose(button, index) {
                photos.querySelectorAll("button").forEach((each) => each.classList.toggle("chosen", each === button));
                const pixels = Float32Array.from(test.images.subarray(index * PIXELS, (index + 1) * PIXELS), (value) => value / 255);
                truth.innerHTML = `It really is: <b>${escape(classes[test.labels[index]])}</b>`;
                predict(pixels, test.labels[index]);
            }

            function deal() {
                photos.replaceChildren();
                for (let i = 0; i < SHOWN; i++) {
                    const index = Math.floor(Math.random() * test.count);
                    const button = document.createElement("button");
                    button.className = "demo-photo";
                    button.setAttribute("role", "listitem");
                    button.setAttribute("aria-label", `Photo ${i + 1}`);
                    const canvas = pictureCanvas();
                    paint(canvas, test.images, index * PIXELS);
                    button.append(canvas);
                    button.addEventListener("click", () => choose(button, index));
                    photos.append(button);
                }
                photos.querySelector("button").click();
            }

            trial.querySelector("[data-more]").addEventListener("click", deal);
            deal();
        }
    });
}
