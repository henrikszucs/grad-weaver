// Attention by hand ("Attention and Transformers"): the lesson's three tokens ask one after the
// other. Each query is compared with every key, softmax makes weights of the scores, and the values
// are mixed by them.

import { between, eased, label, line, number, rect, stepAt, text } from "./draw.js";

const QUERIES = [[2, 0], [1, 1], [0, 3]];
const KEYS = [[2, 0], [0, 2], [1, 1]];
const VALUES = [[1, 0], [0, 1], [1, 1]];
const PHASES = 3;

const vector = (numbers, digits = 0) => `[${numbers.map((value) => number(value, digits)).join(", ")}]`;
const TOKENS = QUERIES.map((query) => {
    const scores = KEYS.map((key) => (query[0] * key[0] + query[1] * key[1]) / Math.sqrt(2));
    const powers = scores.map(Math.exp);
    const weights = powers.map((power) => power / powers.reduce((a, b) => a + b, 0));
    return { query, scores, weights, "answer": [0, 1].map((i) => weights.reduce((sum, weight, j) => sum + weight * VALUES[j][i], 0)) };
});

const row = (index) => 74 + 46 * index;
const box = (name, content, x, y, width) => rect(name, x, y, width, 30, { "rx": 6 }) + text(content, x + width / 2, y + 19.5, "middle", name === "node-accent" ? "on-accent" : "");
const bar = (x, y, width, value) => rect("node", x, y, width, 30) + (value > 0 ? rect("area", x, y, width * value, 30) : "");

export default {
    "seconds": 24,
    "steps": PHASES * TOKENS.length,
    frame(t) {
        const { step, part } = stepAt(t, PHASES * TOKENS.length);
        const last = step === PHASES * TOKENS.length;
        const index = last ? TOKENS.length - 1 : Math.floor(step / PHASES);
        const phase = last ? PHASES : step % PHASES;
        const { query, scores, weights, answer } = TOKENS[index];
        // How much of a phase shows: all of those before, and the one that runs as it grows.
        const shown = (which) => (phase > which ? 1 : (phase === which ? eased(between(part, 0, 0.6)) : 0));
        const rows = KEYS.map((key, j) => box("node", vector(key), 20, row(j), 70)
            + bar(110, row(j), 120, shown(0) * scores[j] / 4.5) + (shown(0) === 1 ? text(number(scores[j], 3), 170, row(j) + 19.5) : "")
            + bar(250, row(j), 120, shown(1) * weights[j]) + (shown(1) === 1 ? text(number(weights[j], 3), 310, row(j) + 19.5) : "")
            + box("node", vector(VALUES[j]), 390, row(j), 70)
            + (shown(2) > 0 ? line("line", 460, row(j) + 15, 460 + 24 * shown(2), row(j) + 15, { "style": `stroke-width:${number(1 + 9 * weights[j], 1)}` }) : "")).join("");
        const titles = ["keys", "scores", "weights", "values"].map((title, column) => label(title, [55, 170, 310, 425][column], 64)).join("");
        const best = scores.indexOf(Math.max(...scores));
        const told = [
            `Token ${index} compares its query ${vector(query)} with every key: the dot products, divided by √2, are the scores.`,
            `Softmax turns token ${index}'s scores into weights that add up to 1. ${index === 1 ? "The scores are equal, and so are the weights." : `Key ${best} fits best, and gets ${number(100 * weights[best])}%.`}`,
            `The answer to token ${index}: each value times its weight, added up, is ${vector(answer, 3)}.`,
            "Every token has its answer. In a network all tokens ask at the same time, as one product of matrices."
        ];
        return {
            "picture": text(`token ${index} asks`, 20, 25, "start") + box("node-accent", vector(query), 110, 6, 70) + titles + rows
                + line("edge", 490, row(0), 490, row(2) + 30) + text("answer", 390, 237, "end") + (shown(2) === 1 ? box("node-accent", vector(answer, 3), 400, 218, 120) : box("node", "", 400, 218, 120)),
            "text": told[phase]
        };
    }
};
