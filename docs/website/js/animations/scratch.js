// The network of "A network from scratch" while it learns: its answer for every pair of inputs, as
// a map, after more and more rounds. The same start and the same steps as the lesson's program.

import { circle, label, number, randomFrom, rect, stepAt, text } from "./draw.js";

const EXAMPLES = [[[0, 0], 0], [[0, 1], 1], [[1, 0], 1], [[1, 1], 0]];
const [HIDDEN, RATE, STEPS, CELLS] = [4, 0.1, 40, 16];
// The rounds shown: a few more each time, from 0 to 1000.
const ROUNDS = Array.from({ "length": STEPS + 1 }, (_, step) => Math.round(1001 ** (step / STEPS) - 1));
const [LEFT, TOP, SIDE] = [40, 20, 200];
// The map goes from -0.25 to 1.25 in both inputs.
const X = (value) => LEFT + (value + 0.25) / 1.5 * SIDE;
const Y = (value) => TOP + SIDE - (value + 0.25) / 1.5 * SIDE;

const random = randomFrom(1);
const start = () => random() * 2 - 1;
const hidden = Array.from({ "length": HIDDEN }, () => ({ "weights": [start(), start()], "bias": start() }));
const output = { "weights": Array.from({ "length": HIDDEN }, start), "bias": start() };
const sum = (neuron, inputs) => neuron.weights.reduce((total, weight, i) => total + weight * inputs[i], neuron.bias);

function answer(inputs) {
    const middle = hidden.map((neuron) => Math.tanh(sum(neuron, inputs)));
    return { middle, "result": sum(output, middle) };
}

function learn(inputs, target) {
    const { middle, result } = answer(inputs);
    const error = result - target;
    hidden.forEach((neuron, i) => {
        const part = error * output.weights[i] * (1 - middle[i] ** 2);
        neuron.weights = neuron.weights.map((weight, j) => weight - RATE * part * inputs[j]);
        neuron.bias -= RATE * part;
    });
    output.weights = output.weights.map((weight, i) => weight - RATE * error * middle[i]);
    output.bias -= RATE * error;
}

// What a round looks like: the map, and the answers to the four examples.
function shown(round) {
    const cell = SIDE / CELLS;
    let map = "";
    for (let row = 0; row < CELLS; row++) {
        for (let column = 0; column < CELLS; column++) {
            const { result } = answer([-0.25 + (column + 0.5) * 1.5 / CELLS, 1.25 - (row + 0.5) * 1.5 / CELLS]);
            map += rect("dot", LEFT + column * cell, TOP + row * cell, cell + 0.5, cell + 0.5, { "fill-opacity": 0.75 * Math.min(Math.max(result, 0), 1) });
        }
    }
    const answers = EXAMPLES.map(([inputs, target], index) => {
        const { result } = answer(inputs);
        const right = Math.abs(result - target) < 0.5;
        const y = 60 + 42 * index;
        return circle("node", X(inputs[0]), Y(inputs[1]), 11) + text(target, X(inputs[0]), Y(inputs[1]) + 4.5)
            + rect(right ? "node-accent" : "node", 280, y - 20, 210, 30, { "rx": 6 })
            + text(`${inputs.join(" and ")}: ${number(result, 2)}, should be ${target}`, 385, y - 0.5, "middle", right ? "on-accent" : "");
    }).join("");
    const wrong = EXAMPLES.filter(([inputs, target]) => Math.abs(answer(inputs).result - target) >= 0.5).length;
    return { "picture": map + rect("edge", LEFT, TOP, SIDE, SIDE) + label("first input →", LEFT + SIDE / 2, TOP + SIDE + 18) + label("↑ second input", LEFT, TOP - 7, "start") + label("the answers now", 385, 26) + answers, wrong };
}

const FRAMES = [];
let round = 0;
for (const until of ROUNDS) {
    for (; round < until; round++) {
        EXAMPLES.forEach(([inputs, target]) => learn(inputs, target));
    }
    FRAMES.push(shown(until));
}

export default {
    "seconds": 16,
    "steps": STEPS,
    frame(t) {
        const { step } = stepAt(t, STEPS);
        const { picture, wrong } = FRAMES[step];
        const told = ROUNDS[step] === 0
            ? "Before learning, the weights are random, and so are the answers. A dark place on the map means an answer near 1."
            : `After round ${ROUNDS[step]}: ${wrong === 0 ? "all four answers are on the right side. The map has a band of 1 between two corners of 0." : `${wrong} of the 4 answers ${wrong === 1 ? "is" : "are"} still on the wrong side.`}`;
        return { picture, "text": told };
    }
};
