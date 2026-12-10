// A line finds its place among the points: gradient descent on the 100 points of "A first model",
// with the errors of some of them.

import { circle, label, line, mix, number, stepAt, text } from "./draw.js";
import { descent, lossOf, POINTS } from "./points.js";

const STEPS = 40;
const LINES = descent(0.05, STEPS);
const X = (x) => 250 + 46.7 * x;
const Y = (y) => 177 - 27.4 * y;

const AXES = line("axis", 40, Y(0), 460, Y(0)) + line("axis", X(0), 20, X(0), 285)
    + label("x", 460, Y(0) + 16, "end") + label("y", X(0) + 8, 28, "start")
    + [-2, 2].map((x) => label(number(x), X(x), Y(0) + 16)).join("") + [2, 4].map((y) => label(number(y), X(0) - 6, Y(y) + 4, "end")).join("");
const DOTS = POINTS.map(([x, y]) => circle("dot", X(x), Y(y), 2.5)).join("");

export default {
    "seconds": 10,
    "steps": STEPS,
    frame(t) {
        const { step, part } = stepAt(t, STEPS);
        const [w, b] = LINES[step].map((value, index) => mix(value, (LINES[step + 1] ?? LINES[step])[index], part));
        const loss = lossOf([w, b]);
        const misses = POINTS.filter((_, index) => index % 4 === 0).map(([x, y]) => line("miss", X(x), Y(y), X(x), Y(w * x + b))).join("");
        const rule = `y = ${number(w, 2)}x + ${number(b, 2)}`;
        return {
            "picture": AXES + misses + DOTS + line("line", X(-2.2), Y(-2.2 * w + b), X(2.2), Y(2.2 * w + b))
                + text(rule, 460, 250, "end") + text(`loss ${number(loss, 3)}`, 460, 270, "end"),
            "text": step === 0 && part === 0
                ? "Before training, the line is flat: w and b are 0. The thin lines are its errors at every fourth point."
                : (step === STEPS
                    ? `After ${STEPS} steps the line runs through the points. What is left of the errors is mostly the noise.`
                    : `Step ${step}: each step turns and lifts the line a little, so that the errors get shorter.`)
        };
    }
};
