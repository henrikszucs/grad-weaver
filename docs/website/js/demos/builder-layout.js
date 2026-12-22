// The page of the network builder (builder.js): what the reader chooses, and where the picture of
// the network, the losses and the words about them go.

import { escape } from "../pages.js";
import { ACTIVATIONS, OPTIMIZERS, REGULARIZERS } from "./builder-model.js";
import { INPUTS, pointsOf, PROBLEMS, SIDE } from "./builder-problems.js";
import { colorsOf, placeOfValue, PLAYER } from "./live.js";

/** The most hidden layers, and the most neurons in one. */
export const MOST = { "layers": 4, "neurons": 8 };

/** Where the builder starts, and what the examples under it set. */
export const START = {
    "problem": "circle", "noise": 0, "names": ["x", "y"], "layers": [4, 2], "activation": "tanh",
    "rate": 0.03, "optimizer": "sgd", "regularizer": "none", "batch": 10, "share": 0.5
};

const EXAMPLES = [
    ["A network without a hidden layer", { "problem": "circle", "layers": [] }, "It can only draw a straight border, so it never gets the circle."],
    ["Help it with better inputs", { "problem": "circle", "layers": [], "names": ["xx", "yy"] }, "Still no hidden layer, but now it gets x² and y². With them, the circle is easy."],
    ["The spiral", { "problem": "spiral", "layers": [8, 8], "names": ["x", "y", "sinx", "siny"], "optimizer": "adam" }, "The hardest one. It needs many neurons, the two waves as inputs, and a good optimizer."],
    ["Learning by heart", { "problem": "circle", "layers": [8, 8], "noise": 0.8, "share": 0.2, "optimizer": "adam" }, "Few and noisy points, and a large network: the training loss falls while the test loss rises. This is overfitting."]
];
/** What the example at `index` sets, all else as at the start. */
export const exampleOf = (index) => ({ ...structuredClone(START), ...structuredClone(EXAMPLES[index][1]) });

const select = (key, label, options) => `<div class="field label suffix border small">
    <select data-${key}>${options.map(([value, text]) => `<option value="${value}"${String(START[key]) === String(value) ? " selected" : ""}>${escape(text)}</option>`).join("")}</select>
    <label>${label}</label><i>arrow_drop_down</i>
</div>`;
const titled = (choices) => Object.entries(choices).map(([name, { title }]) => [name, title]);
const same = (values) => values.map((value) => [value, String(value)]);

export const LAYOUT = `<h2 class="h6">1. Choose a problem</h2>
    <p>
        Each point has a place and a colour. The network sees the place and has to say the colour:
        orange or blue. In the two problems with shades, it has to say how much.
    </p>
    <div class="net-problems" role="group" aria-label="Problems">${Object.entries(PROBLEMS).map(([name, { title }]) => `<button class="net-problem" data-problem="${name}" aria-pressed="false"><canvas width="96" height="96"></canvas><span>${escape(title)}</span></button>`).join("")}</div>
    <nav class="wrap demo-controls" data-own hidden>
        <button class="net-ink" data-ink="1" aria-pressed="true"><i>circle</i><span>Blue points</span></button>
        <button class="net-ink" data-ink="-1" aria-pressed="false"><i>circle</i><span>Orange points</span></button>
        <button class="border" data-clear><i>delete</i><span>Remove all</span></button>
        <span class="small-text">Click or draw in the large picture below.</span>
    </nav>
    <h2 class="h6">2. Build the network</h2>
    <p>
        The network gets the place of a point as two numbers: <b>x</b> says how far right it is, and
        <b>y</b> how far up. The other inputs are made from these two. Click an input to use it or
        not. Add layers, and add neurons with + and −.
    </p>
    <nav class="wrap demo-controls">
        <div class="net-layers"><button class="circle border small" data-shallower aria-label="One hidden layer less"><i>remove</i></button>
            <span data-depth></span>
            <button class="circle border small" data-deeper aria-label="One hidden layer more"><i>add</i></button></div>
        ${select("activation", "Activation", titled(ACTIVATIONS))}
        ${select("rate", "Learning rate", same([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]))}
    </nav>
    <details class="net-more">
        <summary>More settings</summary>
        <nav class="wrap demo-controls">
            ${select("optimizer", "Optimizer", titled(OPTIMIZERS))}
            ${select("regularizer", "Regularization", titled(REGULARIZERS))}
            ${select("batch", "Points in a batch", same([1, 5, 10, 20, 50]))}
            ${select("share", "Points for training", [[0.2, "20 %"], [0.5, "50 %"], [0.8, "80 %"]])}
            ${select("noise", "Noise", [[0, "None"], [0.2, "A little"], [0.5, "Some"], [0.8, "A lot"]])}
        </nav>
    </details>
    <h2 class="h6">3. Watch it learn</h2>
    <div class="net-bar">
        ${PLAYER}
        <div class="field label suffix border small">
            <select data-speed><option value="150">Slow</option><option value="33" selected>Normal</option><option value="0">Fast</option></select>
            <label>Speed</label><i>arrow_drop_down</i>
        </div>
    </div>
    <div class="net" data-network></div>
    <p class="net-note" data-note>Loading GradWeaver…</p>
    <div class="grid">
        <div class="s12 m6">
            <p class="net-numbers" data-numbers></p>
            <label class="checkbox"><input type="checkbox" data-tests><span>Show the test points too (dark rings)</span></label>
        </div>
        <div class="s12 m6">
            <svg class="live-chart" role="img" aria-label="The training loss and the test loss after each epoch"></svg>
            <p class="live-legend"><span class="line">training loss</span><span class="line-2">test loss</span></p>
        </div>
    </div>
    <h2 class="h6">How to read the picture</h2>
    <ul>
        <li>Each small square is a <b>neuron</b>. It shows what the neuron gives at every place: orange below 0, blue above 0, and pale near 0.</li>
        <li>Each line is a <b>weight</b>. Thick lines count a lot. Blue ones add, orange ones take away.</li>
        <li>The large square is the network's <b>answer</b>. Move over it to follow one point through the network.</li>
        <li>Point at a neuron to see it large, with its weights.</li>
    </ul>
    <h2 class="h6">Try it</h2>
    <div class="grid">${EXAMPLES.map(([title, , says], index) => `<div class="s12 m6"><button class="net-example" data-example="${index}"><b>${escape(title)}</b><span>${escape(says)}</span></button></div>`).join("")}</div>
    <p>
        The lessons <a class="link" href="#/learn/neural-networks">Neural networks</a> and
        <a class="link" href="#/learn/generalization">Overfitting and generalization</a> explain what
        you see here. The idea of this page comes from
        <a class="link" href="https://playground.tensorflow.org/">TensorFlow Playground</a>.
    </p>`;

/** Draws the small picture of each problem on its button. */
export function drawProblems(body) {
    const colors = colorsOf(body);
    for (const button of body.querySelectorAll("[data-problem]")) {
        const context = button.querySelector("canvas").getContext("2d");
        context.clearRect(0, 0, 96, 96);
        const points = button.dataset.problem === "own" ? OWN : pointsOf(button.dataset.problem, { "count": 200 });
        for (const { x, y, value } of points) {
            const at = 3 * placeOfValue(value);
            context.beginPath();
            context.arc((x / SIDE + 1) * 48, (1 - y / SIDE) * 48, 3, 0, 2 * Math.PI);
            context.fillStyle = `rgb(${colors.slice(at, at + 3).join(",")})`;
            context.fill();
        }
    }
}

/** The points that "Your own" starts with: a few of each colour, to go on from. */
export const OWN = [[-3, 2, 1], [-2.2, 2.8, 1], [-1.8, 1.6, 1], [-3.4, 3.2, 1], [2.4, -2, -1], [3.2, -1.4, -1], [1.8, -2.8, -1], [3, -3, -1]].map(([x, y, value]) => ({ x, y, value }));

const listed = (words) => words.join(", ");
const number = (value) => value.toFixed(2).replace("-", "−");

/** A neuron in words ("layer:unit"): its bias, and the weight of each of its inputs. */
export function neuronInWords(node, { names, weights }) {
    const [layer, unit] = node.split(":").map(Number);
    if (layer === 0) {
        const { text, says } = INPUTS[names[unit]];
        return `${text}: ${says}.`;
    }
    const { kernel, bias, units } = weights[layer - 1];
    const inputs = Array.from({ "length": kernel.length / units }, (_, i) => `${layer === 1 ? INPUTS[names[i]].text : `neuron ${i + 1}`}: ${number(kernel[i * units + unit])}`);
    return `Neuron ${unit + 1} of layer ${layer}. Its weights: ${listed(inputs)}. Its bias: ${number(bias[unit])}.`;
}

/** The answer at a place in words. */
export function answerInWords({ x, y }, answer, kind) {
    const where = `At x = ${number(x)}, y = ${number(y)}, the network says`;
    if (kind === "numbers") {
        return `${where} ${number(answer)}.`;
    }
    const blue = (answer + 1) / 2;
    return `${where} ${blue >= 0.5 ? "blue" : "orange"}, and is ${Math.round(100 * Math.max(blue, 1 - blue))} % sure.`;
}

/** How far the training is: the losses and the share of test points it is right on. */
export function numbersInWords(epoch, training, testing, tests) {
    const loss = (value) => Number.isFinite(value) ? value.toFixed(3) : "–";
    return `Epoch <b>${epoch}</b><br>Training loss <b>${loss(training.loss)}</b> · test loss <b>${loss(testing.loss)}</b>`
        + (testing.right === null ? "" : `<br>Right on <b>${Math.round(100 * testing.right)} %</b> of the ${tests} test points, which it never learns from`);
}
