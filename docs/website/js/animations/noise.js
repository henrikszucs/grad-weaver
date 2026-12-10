// Diffusion's way into noise ("Generative models"): the lesson's shirt of 10 x 10 pixels at any of
// the 1,000 steps of the demo's schedule: a part of the picture and a part of the noise, added.

import { ALPHA_BAR, normalFrom, randomFrom, STEPS } from "../demos/diffusion.js";
import { label, number, rect, text } from "./draw.js";

const SHIRT = ["..##..##..", ".########.", "##########", "#.######.#", "..######..", "..######..", "..######..", "..######..", "..######..", ".........."]
    .flatMap((row) => [...row].map((pixel) => (pixel === "#" ? 1 : -1)));
const normal = normalFrom(randomFrom(3));
const NOISE = SHIRT.map(() => normal());
const PIXEL = 14;

// Pixels from -1 (empty) to 1 (full), in a frame.
const picture = (pixels, left) => rect("node", left, 30, 10 * PIXEL, 10 * PIXEL) + pixels.map((value, index) => {
    const strength = Math.min(Math.max((value + 1) / 2, 0), 1);
    return strength < 0.005 ? "" : rect("dot", left + PIXEL * (index % 10), 30 + PIXEL * Math.floor(index / 10), PIXEL, PIXEL, { "fill-opacity": strength, "shape-rendering": "crispEdges" });
}).join("");

export default {
    "seconds": 12,
    "steps": 20,
    frame(t) {
        const step = Math.round(t * (STEPS - 1));
        const keep = Math.sqrt(ALPHA_BAR[step]);
        const add = Math.sqrt(1 - ALPHA_BAR[step]);
        const texts = [
            [0, "The shirt is still clear."],
            [150, "The noise covers the shirt, but its shape still shows."],
            [350, "Little of the shirt is left."],
            [700, "The shirt is lost in the noise. A network starts here to make a picture: drag the bar back to see the way it learns to go."]
        ];
        return {
            "picture": picture(SHIRT, 10) + text("+", 170, 105) + picture(NOISE, 190) + text("=", 350, 105) + picture(SHIRT.map((value, index) => keep * value + add * NOISE[index]), 370)
                + label("the picture", 80, 20) + label("noise", 260, 20) + label(`step ${step}`, 440, 20)
                + text(`× ${number(keep, 3)}`, 80, 192) + text(`× ${number(add, 3)}`, 260, 192),
            "text": `Step ${step}: ${number(keep, 3)} of the picture and ${number(add, 3)} of the noise. ${texts.findLast(([from]) => step >= from)[1]}`
        };
    }
};
