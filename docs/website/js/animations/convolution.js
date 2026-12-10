// A convolution ("Images"): the lesson's 3 x 3 kernel slides over its 5 x 5 input, and each place
// gives one number of the output.

import { between, eased, label, line, mix, number, rect, stepAt, text } from "./draw.js";

const INPUT = [[0, 0, 2, 0, 0], [0, 1, 2, 0, 0], [0, 0, 2, 1, 0], [0, 0, 2, 0, 0], [1, 0, 2, 0, 0]];
const KERNEL = [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]];
const CELL = 32;
// Per place, the sums of the products of the kernel's rows.
const PLACES = Array.from({ "length": 9 }, (_, index) => {
    const [row, column] = [Math.floor(index / 3), index % 3];
    return { row, column, "sums": KERNEL.map((weights, i) => weights.reduce((sum, weight, j) => sum + weight * INPUT[row + i][column + j], 0)) };
});
const OUTPUT = PLACES.map(({ sums }) => sums.reduce((a, b) => a + b, 0));

const cell = (name, left, top, row, column, value) => rect(name, left + CELL * column, top + CELL * row, CELL, CELL)
    + (value === null ? "" : text(number(value), left + CELL * (column + 0.5), top + CELL * (row + 0.5) + 4.5, "middle", name === "node-accent" ? "on-accent" : ""));
const grid = (values, left, top) => values.map((cells, row) => cells.map((value, column) => cell("node", left, top, row, column, value)).join("")).join("");

const STILL = grid(INPUT, 20, 34) + grid(KERNEL, 232, 66) + label("input, 5 × 5", 100, 22) + label("kernel, 3 × 3", 280, 54) + label("output, 3 × 3", 426, 54)
    + line("axis", 200.8, 111, 211.2, 117) + line("axis", 200.8, 117, 211.2, 111) + line("axis", 206, 108, 206, 120) + text("=", 353, 118);

export default {
    "seconds": 18,
    "steps": PLACES.length,
    frame(t) {
        const { step, part } = stepAt(t, PLACES.length);
        // A step: the number of the place appears, then the kernel slides on to the next.
        const at = PLACES[Math.min(step, PLACES.length - 1)];
        const next = PLACES[Math.min(step + 1, PLACES.length - 1)];
        const slid = eased(between(part, 0.7, 1));
        const left = 20 + CELL * mix(at.column, next.column, slid);
        const top = 34 + CELL * mix(at.row, next.row, slid);
        const done = step + (part >= 0.35 || step === PLACES.length ? 1 : 0);
        const output = OUTPUT.map((value, index) => cell(index === step && index < done && slid === 0 ? "node-accent" : "node", 378, 66, Math.floor(index / 3), index % 3, index < done ? value : null)).join("");
        const sums = at.sums.map((sum) => (sum < 0 ? `(${number(sum)})` : number(sum))).join(" + ");
        return {
            "picture": STILL + output + rect("window", left, top, 3 * CELL, 3 * CELL),
            "text": step === PLACES.length
                ? "All 9 places are done. Down the middle, where the line of 2s is, the output is 10, 10 and 11; beside it, it is below zero."
                : `Place ${step + 1} of 9: each number under the kernel times the weight on it. The three rows give ${sums} = ${number(OUTPUT[step])}.`
        };
    }
};
