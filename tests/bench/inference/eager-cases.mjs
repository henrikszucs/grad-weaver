// GradWeaver's eager ops and Computations timed on one backend, in a process of its own: the cases
// of eager.mjs, through the public API (gw.ops.eager, gw.ops.Computation). Prints a line of JSON per
// case. A CPU backend runs eager ops as the default CPU backend, a GPU backend on tensors moved to
// a resource of it.
//
//   node tests/bench/inference/eager-cases.mjs <backend> [--quick] [--threads n]
//
// It uses the sources (src/).

import gw from "../../../src/index.js";
import { setDefaultBackend } from "../../../src/backend/registry.js";

const [backend, ...flags] = process.argv.slice(2);
const quick = flags.includes("--quick");
const threads = flags.includes("--threads") ? Number(flags[flags.indexOf("--threads") + 1]) : 1;
const emit = (line) => console.log(JSON.stringify({ "framework": "GradWeaver", backend, ...line }));
const { eager, Computation } = gw.ops;
const { Tensor } = gw.data;

if (!(await gw.backend.isAvailable(backend))) {
    emit({ "error": "not available here" });
    process.exit(0);
}
const cpu = backend === "js" || backend === "wasm";
let resource;
if (cpu) {
    setDefaultBackend(backend);
    resource = await gw.backend.addResource({ backend, "options": { threads } });
} else {
    resource = await gw.backend.addResource({ backend });
}

const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const round = (value) => Math.round(value * 10) / 10;

/**
 * Times `once()`, which resolves to a tensor: callUs, the median time of a call awaited; and
 * throughputUs, `count` calls awaited one after another and one wait for the device at the end (a
 * read of the last result), per call, the device's work included, as TensorFlow.js's and
 * PyTorch's are timed.
 */
async function timed(once, { calls = quick ? 30 : 300, seconds = quick ? 0.3 : 2, count = quick ? 20 : 200 } = {}) {
    for (let k = 0; k < 5; k++) {
        (await once()).dispose();
    }
    const times = [];
    const start = performance.now();
    while (times.length < 10 || (times.length < calls && performance.now() - start < seconds * 1000)) {
        const begin = performance.now();
        const result = await once();
        times.push(performance.now() - begin);
        result.dispose();
    }
    const probe = await once();
    await probe.data();
    probe.dispose();
    const begin = performance.now();
    let last = null;
    for (let k = 0; k < count; k++) {
        last?.dispose();
        last = await once();
    }
    await last.data();
    last.dispose();
    return { "callUs": round(median(times) * 1000), "throughputUs": round(((performance.now() - begin) / count) * 1000) };
}

// The first call of a new signature, in ms, and its result disposed.
async function first(once) {
    const begin = performance.now();
    const result = await once();
    await result.data();
    result.dispose();
    return Math.round((performance.now() - begin) * 1000) / 1000;
}

// A tensor of `shape` where the backend's ops run, of numbers from a seed in [-0.5, 0.5).
let seed = 1;
async function tensorOf(shape) {
    const size = shape.reduce((product, length) => product * length, 1);
    const values = new Float32Array(size);
    for (let index = 0; index < size; index++) {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        values[index] = seed / 2147483648 - 0.5;
    }
    const host = new Tensor(values, shape);
    if (cpu) {
        return host;
    }
    const there = await host.to(resource);
    host.dispose();
    return there;
}

// One op at each size: its first call, and its later ones.
const CASES = [
    ["exp", [1, 1000, 1000000], (x) => eager.exp(x)],
    ["add", [1, 1000, 1000000], (x, y) => eager.add(x, y)],
    ["mul by a number", [1000], (x) => eager.mul(x, 0.5)],
    ["reduceSum", [1000000], (x) => eager.reduceSum(x)]
];
for (const [label, sizes, call] of CASES) {
    for (const size of sizes) {
        const x = await tensorOf([size]);
        const y = await tensorOf([size]);
        emit({ "case": label, size, "firstMs": await first(() => call(x, y)), ...(await timed(() => call(x, y))) });
        x.dispose();
        y.dispose();
    }
}
{
    const a = await tensorOf([1000, 1000]);
    const b = await tensorOf([1000, 1000]);
    const options = { "calls": 10, "count": cpu ? 3 : 50 };
    emit({ "case": "matmul", "size": 1000000, "firstMs": await first(() => eager.matmul(a, b)), ...(await timed(() => eager.matmul(a, b), options)) });
    a.dispose();
    b.dispose();
}

// A shape not seen before, each call: its step is prepared, and a GPU compiles its kernels.
{
    const firsts = [];
    for (let k = 1; k <= 5; k++) {
        const x = await tensorOf([1000 + 7 * k]);
        firsts.push(await first(() => eager.exp(x)));
        x.dispose();
    }
    emit({ "case": "exp, a new shape each call", "firstMs": firsts });
}

// Ten element-wise ops: as ten eager calls, and as one Computation.
const chain = new Computation({
    "call": (ops, x, scale) => {
        let y = x;
        for (let k = 0; k < 5; k++) {
            y = ops.add(ops.mul(y, scale), 1);
        }
        return y;
    }
});
for (const size of [1000, 1000000]) {
    const x = await tensorOf([size]);
    const eagerly = async () => {
        let y = x;
        for (let k = 0; k < 5; k++) {
            const scaled = await eager.mul(y, 0.5);
            if (y !== x) {
                y.dispose();
            }
            y = await eager.add(scaled, 1);
            scaled.dispose();
        }
        return y;
    };
    const options = { "calls": quick ? 10 : 100, "count": quick ? 10 : 100 };
    emit({ "case": "10 element-wise ops", size, "eager": await timed(eagerly, options), "computation": await timed(() => chain.run([x, 0.5]), options) });
    x.dispose();
}
chain.dispose();

// Reading back: an op and its values, as a loop that looks at every result does.
{
    const x = await tensorOf([1000]);
    const times = [];
    for (let k = 0; k < (quick ? 30 : 300); k++) {
        const begin = performance.now();
        const y = await eager.exp(x);
        await y.data();
        y.dispose();
        times.push(performance.now() - begin);
    }
    emit({ "case": "exp and data()", "size": 1000, "callUs": round(median(times.slice(5)) * 1000) });
    x.dispose();
}

// The Stable Diffusion example's DDIM step on its latents (4 x 64 x 64): as the example does it,
// the two predictions read back, the step in JavaScript, the latents a tensor where the next
// prediction runs; and as one Computation where the tensors are.
{
    const shape = [1, 4, 64, 64];
    const [latents, noise, wanted] = [await tensorOf(shape), await tensorOf(shape), await tensorOf(shape)];
    const [now, then] = [0.6, 0.7];
    const values = new Float32Array(4 * 64 * 64).fill(0.1);
    const asItIs = async () => {
        const [plain, asked] = await Promise.all([noise.data(), wanted.data()]);
        const next = new Tensor(values.map((value, index) => {
            const guided = plain[index] + 7.5 * (asked[index] - plain[index]);
            const clean = (value - Math.sqrt(1 - now) * guided) / Math.sqrt(now);
            return Math.sqrt(then) * clean + Math.sqrt(1 - then) * guided;
        }), shape);
        if (cpu) {
            return next;
        }
        const there = await next.to(resource);
        next.dispose();
        return there;
    };
    const ddim = new Computation({
        "call": (ops, l, n, w, a, b) => {
            const guided = ops.add(n, ops.mul(ops.sub(w, n), 7.5));
            const clean = ops.div(ops.sub(l, ops.mul(ops.sqrt(ops.sub(1, a)), guided)), ops.sqrt(a));
            return ops.add(ops.mul(ops.sqrt(b), clean), ops.mul(ops.sqrt(ops.sub(1, b)), guided));
        }
    });
    const options = { "calls": quick ? 10 : 100, "count": quick ? 10 : 100 };
    emit({ "case": "DDIM step", "size": 16384, "asItIs": await timed(asItIs, options), "computation": await timed(() => ddim.run([latents, noise, wanted, now, then]), options) });
    ddim.dispose();
    [latents, noise, wanted].forEach((tensor) => tensor.dispose());
}

// What the eager ops' kept steps hold of the resource's memory now, and freed by clear().
const held = gw.memory().bytes[cpu ? (await gw.backend.listResources()).find((each) => each.backend === backend)?.id : resource] ?? 0;
eager.clear();
emit({ "case": "held by kept steps", "heldBytes": held, "afterClear": gw.memory().bytes[resource] ?? 0 });
await gw.backend.removeResource(resource);
