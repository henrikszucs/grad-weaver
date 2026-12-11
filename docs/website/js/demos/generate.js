// The diffusion demo: new pictures of clothing out of random noise. A network trained on
// Fashion-MNIST estimates the noise in a picture, told the kind of clothing it should become;
// taking a little of that noise away, step by step, turns noise into clothing (diffusion.js has
// the arithmetic).

import { escape } from "../pages.js";
import { DATASETS } from "./data.js";
import { denoiseStep, guided, normalFrom, randomFrom, samplingSteps, STEPS } from "./diffusion.js";
import { library, loadModel, placeOf } from "./library.js";
import { ANY_KIND, CLASSES, PIXELS, SIZE } from "./networks.js";
import { paint, pictureCanvas } from "./pictures.js";

const COUNT = 16;
const { classes } = DATASETS["fashion-mnist"];

const LAYOUT = `<article class="round border demo-status"><i>info</i><span data-status>Loading GradWeaver…</span></article>
    <p>
        Each picture starts as pure noise. At every step, the network estimates the noise in it,
        and part of that noise is taken away, until clothing appears. The network learned this
        from Fashion-MNIST's 60,000 photos, each with noise of some strength added, and told what
        kind of clothing each was: it learned to see noise, not to copy photos, so every picture
        it makes is new. Each step it also guesses without the kind, and the difference between
        its two guesses is made larger, which makes the kind clearer.
    </p>
    <nav class="wrap demo-controls">
        <div class="field label suffix border small">
            <select data-kind><option value="all" selected>Every kind</option>${classes.map((name, i) => `<option value="${i}">${escape(name)}</option>`).join("")}</select>
            <label>Kind</label>
            <i>arrow_drop_down</i>
        </div>
        <div class="field label suffix border small">
            <select data-steps><option>10</option><option selected>25</option><option>50</option><option>100</option></select>
            <label>Steps</label>
            <i>arrow_drop_down</i>
        </div>
        <button data-generate disabled><i>auto_awesome</i><span>Make new pictures</span></button>
        <label class="checkbox"><input type="checkbox" data-guess><span>Show the network's guess of the end</span></label>
    </nav>
    <progress data-progress value="0" max="1"></progress>
    <p data-log>More steps take longer, and give cleaner pictures.</p>
    <div class="demo-generated"></div>
    <p class="small-text demo-credit">Trained on ${escape(DATASETS["fashion-mnist"].credit)}.</p>`;

export function mount(body) {
    body.innerHTML = LAYOUT;
    const find = (key) => body.querySelector(`[data-${key}]`);
    const pictures = Array.from({ "length": COUNT }, () => {
        const figure = document.createElement("figure");
        const canvas = pictureCanvas();
        const caption = document.createElement("figcaption");
        caption.className = "small-text";
        figure.append(canvas, caption);
        return { figure, canvas, caption };
    });
    body.querySelector(".demo-generated").append(...pictures.map((picture) => picture.figure));
    const state = { "model": null, "run": 0, "closed": false };

    // The pictures, -1 black to 1 white: the noisy ones, or the network's guess of the end.
    function show(values) {
        pictures.forEach((picture, i) => paint(picture.canvas, values, i * PIXELS, -1, 1));
    }

    // The kind of each picture: the one chosen, or every kind in turn from a random one.
    function kindsOf(choice, uniform) {
        const first = Math.floor(uniform() * CLASSES);
        return Array.from({ "length": COUNT }, (_, i) => choice === "all" ? (first + i) % CLASSES : Number(choice));
    }

    async function generate() {
        const { gw } = await library();
        const run = ++state.run;
        const uniform = randomFrom(Math.floor(Math.random() * 2 ** 32));
        const normal = normalFrom(uniform);
        const steps = samplingSteps(Number(find("steps").value));
        const kinds = kindsOf(find("kind").value, uniform);
        pictures.forEach((picture, i) => {
            picture.caption.textContent = classes[kinds[i]];
        });
        // Each picture twice: told its kind, then told none, for guidance.
        const told = new Float32Array([...kinds, ...kinds.map(() => ANY_KIND)]);
        let images = Float32Array.from({ "length": COUNT * PIXELS }, normal);
        show(images);
        find("log").textContent = `Step 0 of ${steps.length}`;
        find("progress").value = 0;
        const started = performance.now();
        for (let i = 0; i < steps.length; i++) {
            const both = new Float32Array(2 * COUNT * PIXELS);
            both.set(images);
            both.set(images, COUNT * PIXELS);
            const input = new gw.data.Tensor(both, [2 * COUNT, SIZE, SIZE, 1]);
            const step = new gw.data.Tensor(new Float32Array(2 * COUNT).fill(steps[i] / STEPS), [2 * COUNT, 1]);
            const kind = new gw.data.Tensor(told, [2 * COUNT, 1]);
            const [output] = await state.model.predict([input, step, kind]);
            const estimates = await output.data();
            [input, step, kind, output].forEach((tensor) => tensor.dispose());
            if (state.closed || run !== state.run) {
                return;
            }
            const next = denoiseStep(images, guided(estimates), steps[i], i + 1 < steps.length ? steps[i + 1] : -1);
            images = next.images;
            show(find("guess").checked && i + 1 < steps.length ? next.guess : images);
            find("progress").value = (i + 1) / steps.length;
            find("log").textContent = `Step ${i + 1} of ${steps.length}`;
        }
        find("log").textContent = `${COUNT} new pictures in ${((performance.now() - started) / 1000).toFixed(1)} s. Make more, or try another kind or number of steps.`;
    }

    async function start() {
        const { backend } = await library();
        find("status").textContent = "Loading the network…";
        state.model = await loadModel("diffusion");
        if (state.closed) {
            state.model.dispose();
            return;
        }
        find("status").textContent = `The network is ready. It runs on ${placeOf(backend)}.`;
        find("generate").disabled = false;
        await generate();
    }

    find("generate").addEventListener("click", () => {
        generate().catch((error) => {
            find("log").textContent = `It failed: ${error.message}`;
        });
    });
    start().catch((error) => {
        find("status").textContent = `The demo could not start: ${error.message}`;
    });

    // Resolves once the network is freed (the resource goes after it: ./index.js).
    return async () => {
        state.closed = true;
        await state.model?.dispose().catch(() => {});
    };
}
