// Drawing for the demos: 28 x 28 grey pictures into canvases, and a network's chances as bars.

import { escape } from "../pages.js";
import { PIXELS, SIZE } from "./networks.js";

/** A canvas of 28 x 28 pixels, shown larger (its CSS gives the size). */
export function pictureCanvas(className = "demo-picture") {
    const canvas = document.createElement("canvas");
    canvas.width = SIZE;
    canvas.height = SIZE;
    canvas.className = className;
    return canvas;
}

/**
 * Paints one picture of `values` (784 of them from `offset` on) into a canvas: `low` black,
 * `high` white.
 */
export function paint(canvas, values, offset = 0, low = 0, high = 255) {
    const context = canvas.getContext("2d");
    const image = context.createImageData(SIZE, SIZE);
    for (let i = 0; i < PIXELS; i++) {
        const grey = Math.round(255 * Math.min(1, Math.max(0, (values[offset + i] - low) / (high - low))));
        image.data.set([grey, grey, grey, 255], 4 * i);
    }
    context.putImageData(image, 0, 0);
}

/** The list of classes with a bar each, for showChances(). */
export function chanceBars(classes) {
    const list = document.createElement("ol");
    list.className = "demo-bars";
    list.innerHTML = classes.map((name) => `<li><span class="name">${escape(name)}</span><span class="bar"><span></span></span><span class="value"></span></li>`).join("");
    return list;
}

/**
 * Shows chances from 0 to 1 on the bars, the highest marked, and the true class if one is given
 * (`truth`); null empties them.
 */
export function showChances(list, values, truth = null) {
    const best = values === null ? -1 : values.indexOf(Math.max(...values));
    list.querySelectorAll("li").forEach((item, i) => {
        const value = values === null ? 0 : values[i];
        item.querySelector(".bar > span").style.width = `${(100 * value).toFixed(1)}%`;
        item.querySelector(".value").textContent = values === null ? "" : `${Math.round(100 * value)}%`;
        item.classList.toggle("best", i === best);
        item.classList.toggle("truth", i === truth);
    });
}
