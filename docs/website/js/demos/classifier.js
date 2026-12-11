// What the two classifier demos share: the network (the shipped one, or one trained in the page),
// how often it is right on the test pictures, its chances for a picture as bars, and the training
// of a new network from random weights.

import { escape } from "../pages.js";
import { DATASETS, partOf } from "./data.js";
import { chances, library, loadModel, placeOf } from "./library.js";
import { classifiedImages, createClassifier, SIZE } from "./networks.js";
import { chanceBars, showChances } from "./pictures.js";

const percent = (share) => `${(100 * share).toFixed(1)}%`;

function layout(name, kind) {
    return `<article class="round border demo-status"><i>info</i><span data-status>Loading GradWeaver…</span></article>
        <div class="grid">
            <div class="s12 m6" data-trial></div>
            <div class="s12 m6">
                <h2 class="h6">What the network thinks</h2>
                <div data-bars></div>
            </div>
        </div>
        <h2 class="h6">Train your own network</h2>
        <p>
            A new network starts with random weights and learns from ${kind}, right here in your
            browser. An epoch is one pass over all of them. The loss says how wrong the network
            still is: it falls as the network learns. When it is done, it is tested on 1,000
            pictures it has never seen, and the pictures above use it.
        </p>
        <nav class="wrap demo-controls">
            <div class="field label suffix border small">
                <select data-epochs><option value="1">1</option><option value="2" selected>2</option><option value="3">3</option><option value="5">5</option></select>
                <label>Epochs</label>
                <i>arrow_drop_down</i>
            </div>
            <button data-train disabled><i>play_arrow</i><span>Train</span></button>
            <button class="border" data-stop hidden><i>stop</i><span>Stop</span></button>
            <button class="border" data-shipped hidden><i>undo</i><span>Use the shipped network</span></button>
        </nav>
        <progress data-progress value="0" max="1" hidden></progress>
        <p data-log></p>
        <p class="small-text demo-credit">Data: ${escape(DATASETS[name].credit)}.</p>`;
}

/**
 * Draws a classifier demo into `body`: `name` is "mnist" or "fashion-mnist" (its data, and the
 * shipped weights demos/models/<name>.gw); `kind` says in words what it learns from. Once the
 * network is ready, `ready(element, predict)` lets the demo draw its pictures into the element;
 * predict(pixels, truth) shows the network's chances for 784 pixels from 0 to 1. Returns what
 * cleans the demo up.
 */
export function classifierDemo(body, { name, kind, ready }) {
    body.innerHTML = layout(name, kind);
    const find = (key) => body.querySelector(`[data-${key}]`);
    const status = find("status");
    const bars = chanceBars(DATASETS[name].classes);
    find("bars").append(bars);
    const state = { "shipped": null, "trained": null, "model": null, "last": null, "controller": null, "closed": false };

    const say = (html) => {
        status.innerHTML = html;
    };

    async function accuracyOf(gw, model) {
        const test = await partOf(name, "test");
        const { metrics } = await model.evaluate(classifiedImages(gw, test, test.count));
        return metrics[0];
    }

    async function predict(pixels, truth = null) {
        state.last = { pixels, truth };
        if (pixels === null || state.model === null) {
            showChances(bars, null);
            return;
        }
        const { gw } = await library();
        const model = state.model;
        const input = new gw.data.Tensor(pixels, [1, SIZE, SIZE, 1]);
        try {
            const output = await model.predict(input);
            const scores = await output.data();
            output.dispose();
            // Shown only if nothing newer was asked meanwhile.
            if (!state.closed && state.last?.pixels === pixels && state.model === model) {
                showChances(bars, chances(scores), truth);
            }
        } finally {
            input.dispose();
        }
    }

    function use(model, description) {
        state.model = model;
        say(description);
        if (state.last !== null) {
            predict(state.last.pixels, state.last.truth);
        }
    }

    async function start() {
        const { gw, backend } = await library();
        say("Loading the network…");
        state.shipped = await loadModel(name);
        const accuracy = await accuracyOf(gw, state.shipped);
        if (state.closed) {
            return;
        }
        state.shippedText = `The shipped network, trained on 60,000 pictures, is right on <b>${percent(accuracy)}</b> of 1,000 test pictures. It runs on ${escape(placeOf(backend))}.`;
        use(state.shipped, state.shippedText);
        find("train").disabled = false;
        await ready(find("trial"), predict);
    }

    async function train() {
        const { gw, resource } = await library();
        const epochs = Number(find("epochs").value);
        const [progress, log] = [find("progress"), find("log")];
        find("train").disabled = true;
        find("stop").hidden = false;
        progress.hidden = false;
        progress.value = 0;
        log.textContent = "Loading the training pictures…";
        const part = await partOf(name, "train");
        const model = await createClassifier(gw, [resource]);
        const batches = Math.ceil(part.count / 64);
        let epoch = 0;
        state.controller = new AbortController();
        const done = await model.fit(classifiedImages(gw, part, part.count, { "shuffle": true }), {
            epochs,
            "signal": state.controller.signal,
            "callbacks": {
                "onBatchEnd": (batch, logs) => {
                    progress.value = (epoch * batches + batch + 1) / (epochs * batches);
                    log.textContent = `Epoch ${epoch + 1} of ${epochs} · loss ${logs.losses[0].toFixed(3)} · right on ${percent(logs.metrics[0])} of the pictures so far`;
                },
                "onEpochEnd": () => {
                    epoch++;
                }
            }
        });
        find("stop").hidden = true;
        find("train").disabled = false;
        if (state.closed || done.length === 0) {
            log.textContent = state.closed ? "" : "Stopped before the first epoch ended: the network was not kept.";
            await model.dispose();
            return;
        }
        log.textContent = "Testing it on 1,000 pictures it has not seen…";
        const accuracy = await accuracyOf(gw, model);
        log.textContent = `Done: ${done.length} ${done.length === 1 ? "epoch" : "epochs"} over ${part.count.toLocaleString("en")} pictures.`;
        await state.trained?.dispose();
        state.trained = model;
        use(model, `Your network, trained in this page on ${part.count.toLocaleString("en")} pictures, is right on <b>${percent(accuracy)}</b> of 1,000 test pictures.`);
        find("shipped").hidden = false;
    }

    find("train").addEventListener("click", () => {
        train().catch((error) => {
            find("log").textContent = `Training failed: ${error.message}`;
            find("train").disabled = false;
            find("stop").hidden = true;
        });
    });
    find("stop").addEventListener("click", () => state.controller?.abort());
    find("shipped").addEventListener("click", () => {
        find("shipped").hidden = true;
        use(state.shipped, state.shippedText);
    });
    start().catch((error) => {
        say(`The demo could not start: ${escape(error.message)}`);
    });

    // Resolves once the networks are freed (the resource goes after them: ./index.js).
    return async () => {
        state.closed = true;
        state.controller?.abort();
        await Promise.allSettled([state.shipped?.dispose(), state.trained?.dispose()]);
    };
}
