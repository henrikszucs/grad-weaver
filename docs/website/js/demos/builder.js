// The network builder: choose a problem, build a small network, and watch it learn, after the
// idea of TensorFlow Playground. GradWeaver trains the network, an epoch at a time; after each,
// the page reads the weights back and draws every neuron, every weight and the answer
// (builder-view.js). builder-layout.js has the page, builder-problems.js the points and
// builder-model.js the network.

import { answersOf, createNetwork, datasetOf, measured, putWeights, weightsOf } from "./builder-model.js";
import { columnsOf, partsOf, pointsOf, PROBLEMS, SIDE } from "./builder-problems.js";
import { answerInWords, drawProblems, exampleOf, LAYOUT, MOST, neuronInWords, numbersInWords, OWN, START } from "./builder-layout.js";
import { networkView } from "./builder-view.js";
import { library } from "./library.js";
import { lossChart, onAppearance, pointing, startPlayer } from "./live.js";

// The settings chosen from lists, and what a change of each needs: the points made again, or the
// model made again with the weights it has. The learning rate needs neither.
const NEEDS = { "activation": "model", "optimizer": "model", "regularizer": "model", "batch": "points", "share": "points", "noise": "points", "rate": null };
// Drawing with one's own points puts one every so far, in units of the square.
const APART = 0.45;

export function mount(body) {
    body.innerHTML = LAYOUT;
    const find = (key) => body.querySelector(`[data-${key}]`);
    const view = networkView(find("network"));
    const chart = lossChart(body.querySelector(".live-chart"), ["line", "line-2"]);
    const choices = structuredClone(START);
    const state = { "gw": null, "resource": null, "model": null, "weights": null, "parts": [[], []], "columns": [[], []], "dataset": null, "epoch": 0, "seed": 1, "own": structuredClone(OWN), "ink": 1, "drawn": null, "looked": null, "place": null, "failed": false };
    const kindNow = () => PROBLEMS[choices.problem].kind;
    const network = () => ({ ...choices, "kind": kindNow(), "weights": state.weights });

    function draw() {
        if (state.weights === null) {
            return;
        }
        const answer = view.show(network());
        const [training, testing] = state.parts.map((points, index) => measured(points.length === 0 ? [] : answersOf(state.weights, choices.activation, state.columns[index]).at(-1)[0], points, kindNow()));
        find("numbers").innerHTML = numbersInWords(state.epoch, training, testing, state.parts[1].length);
        chart.add(state.epoch, [training.loss, testing.loss]);
        chart.draw();
        find("note").textContent = state.failed ? "The numbers grew without end: the steps were too long. Choose a smaller learning rate, then start again."
            : state.looked !== null ? neuronInWords(state.looked, network())
                : state.place !== null ? answerInWords(state.place, answer, kindNow())
                    : state.epoch === 0 ? "The weights are random, so the answer is only a guess. Press Play." : "Move over the large picture, or point at a neuron.";
    }

    function makePoints() {
        const own = choices.problem === "own";
        state.parts = own ? [state.own, []] : partsOf(pointsOf(choices.problem, { "noise": choices.noise }), choices.share);
        state.columns = state.parts.map((points) => columnsOf(points, choices.names));
        state.dataset = state.parts[0].length === 0 ? null : datasetOf(state.gw, state.parts[0], state.columns[0], kindNow(), choices.batch);
        view.points(state.parts, find("tests").checked);
    }

    // The model for the choices: with new weights and from epoch 0, or with the weights it has.
    async function makeModel(fresh) {
        const { names, layers, activation, optimizer, regularizer } = choices;
        await state.model?.dispose();
        state.model = null;
        state.model = await createNetwork(state.gw, state.resource, { "inputs": names.length, layers, activation, optimizer, regularizer, "kind": kindNow(), "seed": state.seed, "rate": () => choices.rate });
        if (fresh) {
            state.weights = await weightsOf(state.model, layers.length + 1);
            state.epoch = 0;
            state.failed = false;
            chart.clear();
        } else {
            await putWeights(state.gw, state.model, state.weights);
        }
    }

    // Shows the choices on the page's controls.
    function mark() {
        for (const key of Object.keys(NEEDS)) {
            find(key).value = String(choices[key]);
        }
        for (const button of body.querySelectorAll("[data-problem]")) {
            button.setAttribute("aria-pressed", button.dataset.problem === choices.problem);
        }
        const depth = choices.layers.length;
        find("depth").textContent = `${depth} hidden ${depth === 1 ? "layer" : "layers"}`;
        find("shallower").disabled = depth === 0;
        find("deeper").disabled = depth === MOST.layers;
        find("own").hidden = choices.problem !== "own";
        for (const key of ["share", "noise"]) {
            find(key).disabled = choices.problem === "own";
        }
    }

    // Everything anew after `change()`: other points, another network or another start. Nothing is
    // drawn meanwhile, since the old weights are not the new network's.
    const renew = (change = () => {}) => player.run(async () => {
        const focused = Object.entries(document.activeElement?.closest(".net-node, .net-head button")?.dataset ?? {})[0];
        if (state.gw === null) {
            const { gw, resource } = await library("wasm");
            Object.assign(state, { gw, resource });
        }
        change();
        mark();
        state.weights = null;
        state.looked = null;
        view.look(null);
        makePoints();
        await makeModel(true);
        view.lay(network());
        for (const button of body.querySelectorAll("[data-more], [data-less]")) {
            const units = choices.layers[button.dataset.more ?? button.dataset.less];
            button.disabled = units === (button.dataset.more === undefined ? 1 : MOST.neurons);
        }
        // The columns are new: what had the focus gets it again.
        if (focused !== undefined) {
            body.querySelector(`[data-${focused[0]}="${focused[1]}"]`)?.focus({ "preventScroll": true });
        }
        draw();
    });

    async function epoch() {
        if (state.dataset === null || state.failed) {
            player.pause();
            return;
        }
        await state.model.fit(state.dataset, { "epochs": 1 });
        const weights = await weightsOf(state.model, choices.layers.length + 1);
        if (weights.some(({ kernel, bias }) => ![...kernel, ...bias].every((value) => Math.abs(value) < 1e6))) {
            state.failed = true;
            player.pause();
            return;
        }
        state.weights = weights;
        state.epoch++;
    }

    const player = startPlayer(body, {
        "pace": () => Number(find("speed").value),
        "failed": (error) => {
            find("note").textContent = `The training stopped: ${error.message}`;
        },
        "tick": async () => {
            // Fast: as many epochs as fit into a frame.
            const until = performance.now() + (find("speed").value === "0" ? 12 : 0);
            do {
                await epoch();
            } while (performance.now() < until && !state.failed && state.dataset !== null);
            draw();
        }
    });

    for (const [key, needs] of Object.entries(NEEDS)) {
        find(key).addEventListener("change", () => {
            const { value } = find(key);
            player.run(async () => {
                choices[key] = Number.isNaN(Number(value)) ? value : Number(value);
                if (needs === "points") {
                    makePoints();
                } else if (needs === "model") {
                    await makeModel(false);
                }
                draw();
            });
        });
    }
    find("tests").addEventListener("change", () => {
        view.points(state.parts, find("tests").checked);
        draw();
    });
    find("again").addEventListener("click", () => renew(() => {
        state.seed++;
    }));
    find("clear").addEventListener("click", () => player.run(() => {
        state.own = [];
        makePoints();
        draw();
    }));
    find("deeper").addEventListener("click", () => renew(() => {
        choices.layers = [...choices.layers, choices.layers.at(-1) ?? 4].slice(0, MOST.layers);
    }));
    find("shallower").addEventListener("click", () => renew(() => {
        choices.layers = choices.layers.slice(0, -1);
    }));
    body.addEventListener("click", ({ target }) => {
        const button = target.closest("button");
        const { problem, input, more, less, ink, example } = button?.dataset ?? {};
        if (problem !== undefined) {
            renew(() => {
                choices.problem = problem;
            });
        } else if (example !== undefined) {
            renew(() => Object.assign(choices, exampleOf(Number(example))));
            find("network").scrollIntoView({ "block": "center", "behavior": "smooth" });
            player.play();
        } else if (input !== undefined) {
            if (choices.names.length === 1 && choices.names[0] === input) {
                find("note").textContent = "The network needs at least one input.";
                return;
            }
            renew(() => {
                choices.names = choices.names.includes(input) ? choices.names.filter((name) => name !== input) : [...choices.names, input];
            });
        } else if (more !== undefined || less !== undefined) {
            renew(() => {
                choices.layers[more ?? less] = Math.min(MOST.neurons, Math.max(1, choices.layers[more ?? less] + (more === undefined ? -1 : 1)));
            });
        } else if (ink !== undefined) {
            state.ink = Number(ink);
            body.querySelectorAll("[data-ink]").forEach((each) => each.setAttribute("aria-pressed", each === button));
        }
    });

    // A neuron pointed at, or focused, is shown large.
    const look = (node) => {
        if (node !== state.looked) {
            state.looked = node;
            view.look(node);
            draw();
        }
    };
    for (const event of ["pointerover", "focusin"]) {
        find("network").addEventListener(event, ({ target }) => look(target.closest(".net-node:not(.unused)")?.dataset.node ?? null));
    }
    for (const event of ["pointerleave", "focusout"]) {
        find("network").addEventListener(event, () => look(null));
    }

    // The large picture: follow a place through the network, or put one's own points.
    const placeAt = ([across, down]) => ({ "x": (2 * across - 1) * SIDE, "y": (1 - 2 * down) * SIDE });
    const probe = (where) => {
        state.place = where === null ? null : placeAt(where);
        view.probe(state.place);
        draw();
    };
    const put = (where) => {
        const { x, y } = placeAt(where);
        if (choices.problem === "own" && (state.drawn === null || Math.hypot(x - state.drawn.x, y - state.drawn.y) > APART)) {
            state.drawn = { x, y };
            state.own = [...state.own, { x, y, "value": state.ink }];
            player.run(makePoints);
        }
        probe(where);
    };
    pointing(view.map, {
        "move": probe,
        "press": put,
        "drag": put,
        "release": () => {
            state.drawn = null;
        },
        "leave": () => probe(null)
    });

    const recolored = () => {
        drawProblems(body);
        if (state.weights !== null) {
            view.recolor();
        }
    };
    const unwatch = onAppearance(recolored);
    const resized = new globalThis.ResizeObserver(() => {
        if (state.weights !== null) {
            view.place();
            draw();
        }
    });
    drawProblems(body);
    mark();
    renew().then(() => resized.observe(find("network")));

    return async () => {
        unwatch();
        resized.disconnect();
        await player.close();
        await state.model?.dispose();
    };
}
