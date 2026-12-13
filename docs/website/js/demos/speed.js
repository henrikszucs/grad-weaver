// The speed demo: times training and evaluation of the same network, with the same starting
// weights and samples, in GradWeaver, TensorFlow.js and ONNX Runtime Web, on the backends of
// each that the reader ticks and the browser has. Evaluation is a batch from host memory to its
// scores in host memory; training is steps of Adam on batches each library already holds. Before
// it is timed, each library's scores for the batch are compared with GradWeaver's on
// WebAssembly (the largest difference, relative to the largest score).

import { escape } from "../pages.js";
import { notify } from "../notify.js";
import { DOWNLOADS } from "./speed-cdn.js";
import { LIBRARIES } from "./speed-libraries.js";
import { resultsHtml, resultsText } from "./speed-results.js";
import { largestDifference, MODELS, samplesOf, startingWeights, timed } from "./speed-runs.js";

// The training steps of an epoch, which is the call training is timed by.
const STEPS = 8;

const option = (value, text, chosen) => `<option value="${escape(value)}"${chosen ? " selected" : ""}>${escape(text)}</option>`;

function layout() {
    const libraries = LIBRARIES.map((library) => `<div class="s12 m4">
        <h3 class="small-text bold">${escape(library.name)} <span class="speed-version" data-version="${library.id}"></span></h3>
        ${library.backends.map((backend) => `<label class="checkbox speed-choice">
            <input type="checkbox" data-choice="${library.id}:${backend.id}" disabled>
            <span>${escape(backend.label)}${backend.slow ? " (slow)" : ""}</span>
        </label>`).join("")}
        ${library.id === "gradweaver" ? `<label class="checkbox speed-choice">
            <input type="checkbox" data-single checked>
            <span>Sums in float32 on the CPU, as the others</span>
        </label>` : ""}
        <p class="small-text speed-note">${library.id === "gradweaver" ? "From this site. On the CPU it sums products in float64 unless told otherwise (the compile option accumulate)." : `From the jsDelivr CDN when first run: ${escape(DOWNLOADS[library.id])}.`}${library.trains ? "" : " It cannot train in a browser, so it is timed evaluating only."}</p>
    </div>`).join("");
    return `<article class="round border demo-status"><i>info</i><span data-status>Looking at what this browser has…</span></article>
        <p>
            Each library builds the same network with the same starting weights, then is timed
            evaluating a batch (from your page's memory to the scores back in it) and training on
            batches (Adam, softmax cross-entropy). Calls that compile and plan come first and are
            not timed; the median of several timed passes counts. The samples are random numbers:
            they take as long as real pictures. On the CPU, every library runs on one thread.
        </p>
        <nav class="wrap demo-controls">
            <div class="field label suffix border small">
                <select data-model>${Object.entries(MODELS).map(([name, model], index) => option(name, model.title, index === 2)).join("")}</select>
                <label>Network</label><i>arrow_drop_down</i>
            </div>
            <div class="field label suffix border small speed-narrow">
                <select data-batch>${[1, 16, 64, 128, 256].map((batch) => option(batch, batch, batch === 128)).join("")}</select>
                <label>Batch</label><i>arrow_drop_down</i>
            </div>
            <div class="field label suffix border small">
                <select data-measure>${option("both", "Training and evaluation", true)}${option("evaluation", "Evaluation only")}${option("training", "Training only")}</select>
                <label>Measure</label><i>arrow_drop_down</i>
            </div>
        </nav>
        <div class="grid speed-libraries">${libraries}</div>
        <nav class="wrap demo-controls">
            <button data-run disabled><i>play_arrow</i><span>Run</span></button>
            <button class="border" data-stop hidden><i>stop</i><span>Stop</span></button>
            <button class="border" data-copy hidden><i>content_copy</i><span>Copy the results</span></button>
        </nav>
        <progress data-progress value="0" max="1" hidden></progress>
        <div data-results></div>
        <p class="small-text demo-credit" data-environment></p>`;
}

async function environmentOf() {
    const parts = [navigator.userAgent];
    try {
        const adapter = await navigator.gpu?.requestAdapter();
        const info = adapter?.info;
        if (info) {
            parts.push(`GPU: ${[info.vendor, info.architecture, info.description].filter(Boolean).join(" ")}`);
        }
    } catch {
        // No WebGPU: nothing to say of the GPU.
    }
    parts.push(`${navigator.hardwareConcurrency} logical cores`);
    return parts.join(" · ");
}

export function mount(body) {
    body.innerHTML = layout();
    const find = (key) => body.querySelector(`[data-${key}]`);
    const state = { "rows": [], "batch": 128, "controller": null, "running": null, "closed": false, "environment": "", "model": "" };
    const say = (html) => {
        find("status").innerHTML = html;
    };
    const show = () => {
        find("results").innerHTML = resultsHtml(state.rows, state.batch);
    };

    async function start() {
        for (const library of LIBRARIES) {
            for (const backend of library.backends) {
                const box = body.querySelector(`[data-choice="${library.id}:${backend.id}"]`);
                const available = await backend.available();
                box.disabled = !available;
                box.checked = available && !backend.slow;
                if (!available) {
                    box.nextElementSibling.textContent += " (not in this browser)";
                }
            }
        }
        state.environment = await environmentOf();
        find("environment").textContent = state.environment;
        for (const library of LIBRARIES) {
            body.querySelector(`[data-version="${library.id}"]`).textContent = await library.version();
        }
        say("Tick what to compare, and press Run. A run takes a few seconds for each backend.");
        find("run").disabled = false;
    }

    // One library on one backend: its scores compared, then the measures asked for.
    async function measure(row, { library, backend, model, weights, evaluation, training, reference, signal }) {
        let session = null;
        try {
            session = await library.open(backend.id, model, weights, { "single": find("single").checked });
            if (reference !== null) {
                row.difference = largestDifference(await session.predict(evaluation, state.batch), reference);
                row.evaluation = await timed(() => session.predict(evaluation, state.batch), signal);
                show();
            }
            if (training !== null && library.trains) {
                session.prepare(training, state.batch);
                try {
                    row.training = await timed(() => session.epoch(signal), signal, { "warmup": 2 }) / STEPS;
                } catch (error) {
                    if (signal.aborted) {
                        throw error;
                    }
                    // What it evaluated stays: a backend may lack only the gradients' kernels.
                    row.trainingFailed = true;
                    row.note = `Training failed: ${error.message}`;
                }
            }
        } finally {
            await session?.dispose();
        }
    }

    async function run() {
        const model = MODELS[find("model").value];
        const kind = find("measure").value;
        state.batch = Number(find("batch").value);
        state.model = model.title;
        const chosen = [...body.querySelectorAll("[data-choice]:checked")].map((box) => {
            const [libraryId, backendId] = box.dataset.choice.split(":");
            const library = LIBRARIES.find((each) => each.id === libraryId);
            return { library, "backend": library.backends.find((each) => each.id === backendId) };
        }).filter(({ library }) => kind !== "training" || library.trains);
        if (chosen.length === 0) {
            say("Tick at least one backend that can do what is measured.");
            return;
        }
        const controller = new AbortController();
        state.controller = controller;
        const single = find("single").checked;
        state.rows = chosen.map(({ library, backend }) => ({
            "library": library.id,
            "label": library.id === "gradweaver" && backend.cpu ? `${backend.label}, ${single ? "float32" : "float64"} sums` : backend.label,
            "trains": library.trains
        }));
        show();
        const [progress, runButton, stop] = [find("progress"), find("run"), find("stop")];
        runButton.disabled = true;
        stop.hidden = false;
        find("copy").hidden = true;
        progress.hidden = false;
        progress.value = 0;
        const weights = startingWeights(model);
        const evaluation = samplesOf(model, state.batch, 3).x;
        const training = kind === "evaluation" ? null : samplesOf(model, STEPS * state.batch, 1);
        let reference = null;
        try {
            if (kind !== "training") {
                say("Working out GradWeaver's scores on WebAssembly, which the others are compared with…");
                const session = await LIBRARIES[0].open("wasm", model, weights);
                reference = await session.predict(evaluation, state.batch).finally(() => session.dispose());
            }
            for (const [index, choice] of chosen.entries()) {
                const row = state.rows[index];
                say(`Timing ${escape(choice.library.name)} on ${escape(choice.backend.label)} (${index + 1} of ${chosen.length})…`);
                row.state = "running";
                show();
                try {
                    await measure(row, { ...choice, model, weights, evaluation, training, reference, "signal": controller.signal });
                } catch (error) {
                    if (controller.signal.aborted) {
                        row.note = "stopped";
                        break;
                    }
                    row.note = `failed: ${error.message}`;
                } finally {
                    row.state = "done";
                    progress.value = (index + 1) / chosen.length;
                    if (!state.closed) {
                        show();
                    }
                }
            }
            say(controller.signal.aborted ? "Stopped." : "Done. Hover over a bar for its time; the table has every number.");
        } catch (error) {
            say(controller.signal.aborted ? "Stopped." : `The run failed: ${escape(error.message)}`);
        } finally {
            state.controller = null;
            runButton.disabled = false;
            stop.hidden = true;
            progress.hidden = true;
            find("copy").hidden = state.rows.every((row) => row.training === undefined && row.evaluation === undefined);
        }
    }

    find("run").addEventListener("click", () => {
        state.running = run();
    });
    find("stop").addEventListener("click", () => state.controller?.abort());
    find("copy").addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(resultsText(state.rows, state));
            notify("The results were copied.");
        } catch {
            notify("The results could not be copied.");
        }
    });
    start().catch((error) => say(`The demo could not start: ${escape(error.message)}`));

    return async () => {
        state.closed = true;
        state.controller?.abort();
        await state.running?.catch(() => {});
        // TensorFlow.js keeps its backends (a GPU device each) until told otherwise.
        globalThis.tf?.engine().reset();
    };
}
