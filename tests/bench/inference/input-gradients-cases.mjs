// GradWeaver's ResNet-18 (the zoo's port of torchvision's, tests/zoo/models/resnet.js, on CIFAR's
// 32 x 32 images and 10 classes) on one backend, in a process of its own, for input-gradients.mjs:
// at each batch size, predict(), ops.predict() in a Computation alone, and ops.predict() with the
// gradient of each image's score of a class with respect to the images
// (docs/plans/done/2026-12-30-models-in-computations.md); each the median of calls awaited, its results
// read on the host, and the first call of each Computation (its compilation) apart. Prints a line
// of JSON per case.
//
//   node tests/bench/inference/input-gradients-cases.mjs <backend> [--quick] [--threads n]
//        [--batches 1,32] [--precision float32|bfloat16]
//
// It uses the sources (src/).

import gw from "../../../src/index.js";
import { resnet } from "../../zoo/models/resnet.js";

const [backend, ...flags] = process.argv.slice(2);
const flag = (name, otherwise) => (flags.includes(name) ? flags[flags.indexOf(name) + 1] : otherwise);
const quick = flags.includes("--quick");
const threads = Number(flag("--threads", "8"));
const batches = flag("--batches", "1,32").split(",").map(Number);
const precision = flag("--precision", "float32");
const emit = (line) => console.log(JSON.stringify({ "framework": "GradWeaver", backend, precision, ...line }));
const CLASSES = 10;

if (!(await gw.backend.isAvailable(backend))) {
    emit({ "error": "not available here" });
    process.exit(0);
}
const cpu = backend === "js" || backend === "wasm";
const resource = await gw.backend.addResource({ backend, ...(cpu ? { "options": { threads } } : {}) });

const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const round = (value) => Math.round(value * 100) / 100;

// The milliseconds of `once()` (which resolves to a tensor or a list of them, read and disposed
// here): the first call, and the median of `calls` after `warmup` more.
async function timed(once, { warmup = quick ? 2 : 5, calls = quick ? 5 : 30 } = {}) {
    const call = async () => {
        const started = performance.now();
        const results = [await once()].flat();
        await Promise.all(results.map((tensor) => tensor.data()));
        const ms = performance.now() - started;
        results.forEach((tensor) => tensor.dispose());
        return ms;
    };
    const firstMs = await call();
    for (let k = 0; k < warmup; k++) {
        await call();
    }
    const times = [];
    for (let k = 0; k < calls; k++) {
        times.push(await call());
    }
    return { "firstMs": round(firstMs), "ms": round(median(times)) };
}

// Numbers in [-1, 1) from a seed.
function numbers(count, seed) {
    let state = seed;
    return Float32Array.from({ "length": count }, () => {
        state = (state * 1103515245 + 12345) % 2147483648;
        return 2 * (state / 2147483648) - 1;
    });
}

const { input, output } = resnet(gw, { "classes": CLASSES, "size": [32, 32] });
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "resources": [resource],
    "compile": precision === "float32" ? {} : { precision }
});
const alone = new gw.ops.Computation({ "models": [model], "call": (ops, x) => ops.predict(model, x) });
// The scores, and the gradient of the sum of each image's score of class `sample % classes`.
const withGradient = new gw.ops.Computation({
    "models": [model],
    "call": (ops, x, picks) => {
        const scores = ops.predict(model, x);
        const [gradient] = ops.gradients(ops.reduceSum(ops.mul(ops.cast(scores, "float32"), picks)), [x]);
        return [scores, gradient];
    }
});
try {
    for (const batch of batches) {
        const x = new gw.data.Tensor(numbers(batch * 32 * 32 * 3, batch), [batch, 32, 32, 3]);
        const picks = new gw.data.Tensor(Array.from({ "length": batch * CLASSES }, (_, index) => (index % CLASSES === Math.floor(index / CLASSES) % CLASSES ? 1 : 0)), [batch, CLASSES]);
        try {
            emit({ batch, "case": "predict()", ...await timed(() => model.predict(x)) });
            emit({ batch, "case": "ops.predict()", ...await timed(() => alone.run([x])) });
            emit({ batch, "case": "ops.predict() and the gradient", ...await timed(() => withGradient.run([x, picks])) });
        } finally {
            [x, picks].forEach((tensor) => tensor.dispose());
        }
    }
} catch (error) {
    emit({ "error": error.message });
} finally {
    alone.dispose();
    withGradient.dispose();
    await model.dispose();
    await gw.backend.removeResource(resource);
}
