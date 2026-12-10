// How a hidden layer bends: ReLU hinges, added one after the other, turn a flat line into one that
// follows a wave. The bends are chosen by hand here, on the sine; training would find them.

import { circle, clipped, eased, label, line, number, polyline, stepAt } from "./draw.js";

const BENDS = [-3, -2.2, -1.5, -0.9, 0.9, 1.5, 2.2];
const ENDS = [...BENDS.slice(1), 3];
const SLOPES = BENDS.map((from, index) => (Math.sin(ENDS[index]) - Math.sin(from)) / (ENDS[index] - from));
// A hinge changes the slope at its bend from the piece before to the piece after it.
const WEIGHTS = SLOPES.map((slope, index) => slope - (SLOPES[index - 1] ?? 0));
const BIAS = Math.sin(BENDS[0]);

const hinge = (index, x) => WEIGHTS[index] * Math.max(x - BENDS[index], 0);
const X = (x) => 250 + 70 * x;
const Y = (y) => 135 - 62 * y;
const XS = [...new Set([...BENDS, 3])];
const AXES = line("axis", 40, Y(0), 460, Y(0)) + line("axis", X(0), 15, X(0), 255)
    + [-3, -2, -1, 1, 2, 3].map((x) => label(number(x), X(x), Y(0) + (x < 0 ? -8 : 16))).join("") + [-1, 1].map((y) => label(number(y), X(0) - 6, Y(y) + 4, "end")).join("");
const WAVE = polyline("line-2", Array.from({ "length": 61 }, (_, index) => [X(index / 10 - 3), Y(Math.sin(index / 10 - 3))]), { "stroke-opacity": 0.6 });

export default {
    "seconds": 14,
    "steps": BENDS.length,
    frame(t) {
        const { step, part } = stepAt(t, BENDS.length);
        const grown = eased(part);
        const sum = (x) => BENDS.reduce((total, _, index) => total + (index < step ? 1 : (index === step ? grown : 0)) * hinge(index, x), BIAS);
        const adding = step < BENDS.length && part > 0;
        const alone = adding ? polyline("line-3", [BENDS[0], BENDS[step], 3].map((x) => [X(x), Y(grown * hinge(step, x))])) : "";
        const marks = BENDS.slice(0, step + (adding ? 1 : 0)).map((x) => circle("dot", X(x), Y(sum(x)), 4)).join("");
        const texts = {
            "start": "The wave to follow, and the sum before any hinge: a flat line.",
            "adding": `Hinge ${step + 1} of ${BENDS.length} (dashed) is 0 up to x = ${number(BENDS[step] ?? 0, 1)}. Its weight grows to ${number(WEIGHTS[step] ?? 0, 2)}, and the sum bends there.`,
            "between": `With ${step} ${step === 1 ? "hinge" : "hinges"}, the sum follows the wave up to x = ${number(ENDS[step - 1] ?? 0, 1)}, then runs straight on.`,
            "end": `All ${BENDS.length} hinges together: straight pieces that follow the wave from end to end.`
        };
        return {
            "picture": AXES + clipped("animation-hinges", [34, 10, 432, 250], WAVE + alone + polyline("line", XS.map((x) => [X(x), Y(sum(x))])) + marks),
            "text": texts[adding ? "adding" : (step === 0 ? "start" : (step === BENDS.length ? "end" : "between"))]
        };
    }
};
