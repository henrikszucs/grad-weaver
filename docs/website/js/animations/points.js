// The 100 points of the lessons "A first model" and "How a model learns", near y = 2x + 1, made as
// their programs make them; the loss of a line on them, and the steps of gradient descent.

import { randomFrom } from "./draw.js";

const random = randomFrom(1);
export const POINTS = Array.from({ "length": 100 }, () => {
    const x = random() * 4 - 2;
    return [x, 2 * x + 1 + (random() - 0.5) * 0.6];
});

const mean = (of) => POINTS.reduce((sum, [x, y]) => sum + of(x, y), 0) / POINTS.length;

/** The mean squared error of y = wx + b. */
export const lossOf = ([w, b]) => mean((x, y) => (w * x + b - y) ** 2);

/** The lines of gradient descent from w = 0, b = 0: [w, b] before the first step and after each. */
export function descent(learningRate, steps) {
    const lines = [[0, 0]];
    for (let step = 0; step < steps; step++) {
        const [w, b] = lines[step];
        lines.push([
            w - learningRate * mean((x, y) => 2 * (w * x + b - y) * x),
            b - learningRate * mean((x, y) => 2 * (w * x + b - y))
        ]);
    }
    return lines;
}
