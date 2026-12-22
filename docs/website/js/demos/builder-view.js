// The picture of the builder's network (builder.js): a column per layer, a small picture for each
// neuron of what it answers at every place of the square (orange below 0, blue above), the lines
// between them as thick as their weights, and the network's answer, large, with the points on it.

import { escape } from "../pages.js";
import { ACTIVATIONS, answersOf, valueOf } from "./builder-model.js";
import { columnsOf, INPUTS, SIDE } from "./builder-problems.js";
import { colorsOf, placeOfValue } from "./live.js";

// A picture has this many places on each side.
const PLACES = 50;
const GRID = Array.from({ "length": PLACES * PLACES }, (_, index) => ({
    "x": ((index % PLACES + 0.5) / PLACES * 2 - 1) * SIDE,
    "y": (1 - (Math.floor(index / PLACES) + 0.5) / PLACES * 2) * SIDE
}));

const largest = (column) => column.reduce((most, value) => Math.max(most, Math.abs(value)), 0);

const button = (name, value, icon, label) => `<button class="circle transparent small" data-${name}="${value}" aria-label="${label}" title="${label}"><i>${icon}</i></button>`;

// The words for a layer's column, and its buttons.
const head = (index, units) => `<div class="net-head"><b>Layer ${index + 1}</b><span>${units} ${units === 1 ? "neuron" : "neurons"}</span>
    <div>${button("less", index, "remove", `One neuron less in layer ${index + 1}`)}${button("more", index, "add", `One neuron more in layer ${index + 1}`)}</div></div>`;

const neuron = (layer, unit, label, text = "") => `<button class="net-node" data-node="${layer}:${unit}" aria-label="${escape(label)}"><canvas width="${PLACES}" height="${PLACES}"></canvas>${text}<small></small></button>`;

// The axes of the large picture: x from left to right, y from bottom to top.
function drawAxes(context, size, unit, color) {
    context.strokeStyle = color;
    context.lineWidth = unit;
    context.globalAlpha = 0.35;
    context.beginPath();
    context.moveTo(0, size / 2);
    context.lineTo(size, size / 2);
    context.moveTo(size / 2, 0);
    context.lineTo(size / 2, size);
    context.stroke();
    context.globalAlpha = 1;
}

// The names of the axes, each on a small label at its end, over the points.
function nameAxes(context, size, unit, { color, backgroundColor }) {
    const [width, height, gap] = [28 * unit, 18 * unit, 3 * unit];
    context.font = `600 ${13 * unit}px system-ui, sans-serif`;
    context.textAlign = "center";
    context.textBaseline = "middle";
    for (const [name, x, y] of [["x →", size - width - gap, (size - height) / 2], ["y ↑", (size - width) / 2, gap]]) {
        context.fillStyle = backgroundColor;
        context.beginPath();
        context.roundRect(x, y, width, height, 4 * unit);
        context.fill();
        context.fillStyle = color;
        context.fillText(name, x + width / 2, y + height / 2);
    }
}

/**
 * Draws into `body` (an element of its own) and returns { lay(network), show(network), look(node),
 * probe(place) }. A network here is { names (of its inputs), layers (neurons in each), activation,
 * kind, weights }. `lay` builds the columns, and `show` draws the weights and answers as they
 * are; `look` shows one neuron's answers in the large picture ("layer:unit", or null), and
 * `probe` writes what every neuron answers at one place ({ x, y }, or null).
 */
export function networkView(body) {
    body.innerHTML = `<svg class="net-edges" aria-hidden="true"></svg>
        <div class="net-columns"></div>
        <div class="net-answer">
            <div class="net-head"><b data-title>The answer</b><span data-under></span></div>
            <canvas class="net-map" role="img" aria-label="What the network answers at every place, with the points on it"></canvas>
            <div class="net-scale"><span></span><i></i><span></span></div>
        </div>`;
    const [edges, columns, map] = [".net-edges", ".net-columns", ".net-map"].map((name) => body.querySelector(name));
    // A column is painted here before it is drawn large on the map: a canvas of the page, since
    // Playwright's WebKit on Windows has no OffscreenCanvas.
    const small = Object.assign(document.createElement("canvas"), { "width": PLACES, "height": PLACES });
    const state = { "network": null, "points": [[], []], "tests": false, "looked": null, "place": null, "colors": null, "paths": [] };

    // A column of answers as a picture; `scale` is the size that gets the full colour.
    function paint(context, column, scale) {
        const image = context.createImageData(PLACES, PLACES);
        for (let i = 0; i < column.length; i++) {
            const at = 3 * placeOfValue(column[i] / scale);
            image.data[4 * i] = state.colors[at];
            image.data[4 * i + 1] = state.colors[at + 1];
            image.data[4 * i + 2] = state.colors[at + 2];
            image.data[4 * i + 3] = 255;
        }
        context.putImageData(image, 0, 0);
    }

    function lay(network) {
        const { names, layers } = network;
        state.network = network;
        state.looked = null;
        columns.innerHTML = `<div class="net-column"><div class="net-head"><b>Inputs</b><span>click to use</span></div>${Object.entries(INPUTS).map(([name, { text, says }]) => {
            const used = names.includes(name);
            return `<button class="net-node net-input${used ? "" : " unused"}" data-input="${name}" data-node="0:${used ? names.indexOf(name) : ""}" aria-pressed="${used}" aria-label="Input ${escape(text)}: ${escape(says)}" title="${escape(says)}"><canvas width="${PLACES}" height="${PLACES}"></canvas><span>${escape(text)}</span><small></small></button>`;
        }).join("")}</div>${layers.map((units, index) => `<div class="net-column">${head(index, units)}${Array.from({ "length": units }, (_, unit) => neuron(index + 1, unit, `Neuron ${unit + 1} of layer ${index + 1}`)).join("")}</div>`).join("")}`;
        state.colors = colorsOf(body);
        for (const node of columns.querySelectorAll(".net-input")) {
            const [column] = columnsOf(GRID, [node.dataset.input]);
            paint(node.querySelector("canvas").getContext("2d"), column, largest(column));
        }
        // The lines, a path per weight: from each neuron to each of the next layer.
        const sizes = [names.length, ...layers, 1];
        edges.innerHTML = sizes.slice(1).map((units, layer) => Array.from({ "length": sizes[layer] * units }, (_, index) => `<path data-from="${layer}:${Math.floor(index / units)}" data-to="${layer + 1}:${index % units}"/>`).join("")).join("");
        state.paths = [...edges.children];
        place();
    }

    // Puts the lines where the neurons are now.
    function place() {
        const frame = body.getBoundingClientRect();
        const last = state.network.layers.length + 1;
        const boxes = new Map([...columns.querySelectorAll(".net-node")].map((node) => [node.dataset.node, node.querySelector("canvas").getBoundingClientRect()]));
        const answer = map.getBoundingClientRect();
        const below = answer.top > columns.getBoundingClientRect().bottom - 1;
        for (const path of state.paths) {
            const [from, to] = [boxes.get(path.dataset.from), path.dataset.to === `${last}:0` ? answer : boxes.get(path.dataset.to)];
            const start = [from.right - frame.left, from.top + from.height / 2 - frame.top];
            if (to === answer && below) {
                // On a narrow page the answer is under the columns.
                const end = [to.left + to.width / 2 - frame.left, to.top - frame.top];
                path.setAttribute("d", `M${start}C${start[0] + 18},${start[1]} ${end[0]},${end[1] - 60} ${end}`);
            } else {
                const end = [to.left - frame.left, to.top + to.height / 2 - frame.top];
                const bend = (end[0] - start[0]) / 2;
                path.setAttribute("d", `M${start}C${start[0] + bend},${start[1]} ${end[0] - bend},${end[1]} ${end}`);
            }
        }
    }

    function drawMap(column, scale) {
        const size = Math.round(map.clientWidth * Math.min(globalThis.devicePixelRatio, 2));
        if (map.width !== size) {
            map.width = size;
            map.height = size;
        }
        const context = map.getContext("2d");
        paint(small.getContext("2d"), column, scale);
        context.imageSmoothingQuality = "high";
        context.drawImage(small, 0, 0, size, size);
        const unit = size / map.clientWidth;
        drawAxes(context, size, unit, getComputedStyle(body).color);
        const [training, testing] = state.points;
        for (const [points, ring] of [[training, "#fff"], [state.tests ? testing : [], "#000"]]) {
            for (const { x, y, value } of points) {
                const at = 3 * placeOfValue(value);
                context.beginPath();
                context.arc((x / SIDE + 1) / 2 * size, (1 - y / SIDE) / 2 * size, 3.5 * unit, 0, 2 * Math.PI);
                context.fillStyle = `rgb(${state.colors.slice(at, at + 3).join(",")})`;
                context.fill();
                context.strokeStyle = ring;
                context.lineWidth = 1.25 * unit;
                context.stroke();
            }
        }
        nameAxes(context, size, unit, getComputedStyle(columns.querySelector(".net-node > span")));
        if (state.place !== null) {
            const { x, y } = state.place;
            context.beginPath();
            context.arc((x / SIDE + 1) / 2 * size, (1 - y / SIDE) / 2 * size, 7 * unit, 0, 2 * Math.PI);
            context.strokeStyle = "#000";
            context.lineWidth = 2 * unit;
            context.stroke();
        }
    }

    function show(network = state.network) {
        state.network = network;
        const { names, weights, activation, kind } = network;
        const inputs = columnsOf(GRID, names);
        const answers = answersOf(weights, activation, inputs);
        const scaleOf = (layer, column) => layer > 0 && ACTIVATIONS[activation].bounded ? 1 : Math.max(largest(column), 1e-6);
        answers.slice(0, -1).forEach((units, index) => units.forEach((column, unit) => {
            paint(columns.querySelector(`[data-node="${index + 1}:${unit}"] canvas`).getContext("2d"), column, scaleOf(index + 1, column));
        }));
        // The weights, in the order lay() made their lines.
        let at = 0;
        for (const { kernel } of weights) {
            for (const weight of kernel) {
                const { style } = state.paths[at++];
                style.strokeWidth = Math.min(0.6 + 1.6 * Math.abs(weight), 9).toFixed(2);
                style.stroke = weight < 0 ? "var(--live-low)" : "var(--live-high)";
            }
        }
        const [layer, unit] = state.looked?.split(":").map(Number) ?? [];
        const looked = layer === undefined ? null : [inputs, ...answers][layer][unit];
        drawMap(looked ?? answers.at(-1)[0].map((answer) => valueOf(answer, kind)), looked === null ? 1 : scaleOf(layer, looked));
        for (const path of state.paths) {
            path.classList.toggle("dim", state.looked !== null && path.dataset.to !== state.looked && path.dataset.from !== state.looked);
        }
        const [title, under, ends] = looked === null
            ? ["The answer", kind === "colors" ? "orange or blue?" : "how much?", kind === "colors" ? ["orange", "blue"] : ["−1", "1"]]
            : [layer === 0 ? `Input ${INPUTS[names[unit]].text}` : `Neuron ${unit + 1} of layer ${layer}`, "what it gives", ["below 0", "above 0"]];
        body.querySelector("[data-title]").textContent = title;
        body.querySelector("[data-under]").textContent = under;
        body.querySelectorAll(".net-scale > span").forEach((label, index) => {
            label.textContent = ends[index];
        });
        // What every neuron answers at the place pointed at.
        const at1 = state.place === null ? null : columnsOf([state.place], names);
        const there = at1 === null ? null : [at1, ...answersOf(weights, activation, at1)];
        for (const node of columns.querySelectorAll(".net-node:not(.unused)")) {
            const [from, index] = node.dataset.node.split(":").map(Number);
            node.querySelector("small").textContent = there === null ? "" : there[from][index][0].toFixed(1).replace("-", "−");
        }
        return there === null ? null : valueOf(there.at(-1)[0][0], kind);
    }

    return {
        map,
        lay,
        place,
        show,
        "points": (parts, tests) => {
            state.points = parts;
            state.tests = tests;
        },
        "look": (node) => {
            state.looked = node;
        },
        "probe": (where) => {
            state.place = where;
        },
        "recolor": () => {
            lay(state.network);
            show();
        }
    };
}
