// A ring out of noise ("Make new points"): points of pure noise, and the 49 steps that take the
// noise away, as the project's program does them. The noise in a point is not guessed by a network
// here, but calculated from the ring itself: the best answer a network could learn.

import { circle, label, line, mix, number, randomFrom, stepAt, text } from "./draw.js";

const [STEPS, COUNT] = [50, 120];
const keep = (step) => Math.cos(step / STEPS * Math.PI / 2);
const add = (step) => Math.sin(step / STEPS * Math.PI / 2);
const random = randomFrom(1);
const noise = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const RING = Array.from({ "length": 72 }, (_, index) => [Math.cos(index * Math.PI / 36), Math.sin(index * Math.PI / 36)]);

// The clean point behind a noisy one, on average: each place of the ring counts by how well it fits.
function cleanOf([x, y], step) {
    const [a, b] = [keep(step), add(step)];
    const scores = RING.map(([ringX, ringY]) => a * (x * ringX + y * ringY) / (b * b));
    const best = Math.max(...scores);
    const fits = scores.map((score) => Math.exp(score - best));
    const total = fits.reduce((sum, fit) => sum + fit, 0);
    return [0, 1].map((axis) => fits.reduce((sum, fit, i) => sum + fit * RING[i][axis], 0) / total);
}

const STAGES = [Array.from({ "length": COUNT }, () => [noise(), noise()])];
for (let step = STEPS - 1; step > 0; step--) {
    STAGES.push(STAGES.at(-1).map((point) => {
        const clean = cleanOf(point, step);
        return point.map((value, axis) => keep(step - 1) * clean[axis] + add(step - 1) * (value - keep(step) * clean[axis]) / add(step));
    }));
}
const LAST = STAGES.length - 1;
const X = (x) => 150 + x * 52;
const Y = (y) => 130 + y * 52;

export default {
    "seconds": 14,
    "steps": LAST,
    frame(t) {
        const { step, part } = stepAt(t, LAST);
        const next = STAGES[Math.min(step + 1, LAST)];
        const points = STAGES[step].map((point, i) => circle("dot", X(mix(point[0], next[i][0], part)), Y(mix(point[1], next[i][1], part)), 3.5, { "fill-opacity": 0.7 })).join("");
        const left = add(STEPS - 1 - step);
        const told = [
            [0, "Pure noise: 120 points, thrown at random. There is no ring in them."],
            [1, `Step ${step} of ${LAST}: a little of the noise is taken away. The points start to agree where they belong.`],
            [40, `Step ${step} of ${LAST}: the hole in the middle opens, and the ring appears.`],
            [LAST, "All the noise is gone, and every point has found its place on the ring."]
        ];
        return {
            "picture": points + text("noise left", 420, 90) + line("node", 340, 110, 500, 110, { "style": "stroke-width:14" }) + line("line", 340, 110, 340 + 160 * left, 110, { "style": "stroke-width:14" })
                + text(`${number(100 * left)} %`, 420, 146, "middle", "title") + label(`step ${step}`, 420, 176),
            "text": told.findLast(([from]) => step >= from)[1]
        };
    }
};
