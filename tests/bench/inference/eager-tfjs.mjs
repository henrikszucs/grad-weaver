// TensorFlow.js's eager ops timed on one of its backends, in a process of its own: the cases of
// eager.mjs, as eager-cases.mjs times GradWeaver's. Its ops return at once, their work queued on a
// GPU, so a case gives the time of a call (callUs) and of many calls and one wait for the device
// at the end (throughputUs, per call). It has no step of several ops, only tf.tidy()'s scope, which
// frees and does not fuse: its ten ops and its DDIM step are calls. Prints a line of JSON per case.
//
//   node tests/bench/inference/eager-tfjs.mjs <cpu|webgpu> [--quick]
//
// TensorFlow.js is not a dependency: npm install --no-save @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu

const [backend, ...flags] = process.argv.slice(2);
const quick = flags.includes("--quick");
const emit = (line) => console.log(JSON.stringify({ "framework": "TensorFlow.js", backend, ...line }));

let tf;
try {
    // Its WebGPU backend looks for navigator.gpu, which the webgpu package gives Node.
    if (backend === "webgpu") {
        const { create, globals } = await import("webgpu");
        Object.assign(globalThis, globals);
        Object.defineProperty(globalThis.navigator, "gpu", { "value": create([]), "configurable": true });
    }
    tf = await import("@tensorflow/tfjs");
    if (backend === "webgpu") {
        await import("@tensorflow/tfjs-backend-webgpu");
    }
    await tf.setBackend(backend);
    await tf.ready();
} catch (error) {
    emit({ "error": `not installed or not available (${error.code ?? error.message})` });
    process.exit(0);
}

const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const round = (value) => Math.round(value * 10) / 10;

// Waits until the device has done the work queued so far.
async function settle(tensor) {
    const sum = tf.sum(tensor);
    await sum.data();
    sum.dispose();
}

// callUs: the median time of a call; throughputUs: `count` calls and then a wait, per call.
async function timed(once, { calls = quick ? 30 : 300, seconds = quick ? 0.3 : 2, count = quick ? 20 : 200 } = {}) {
    for (let k = 0; k < 5; k++) {
        once().dispose();
    }
    const probe = once();
    await settle(probe);
    probe.dispose();
    const times = [];
    const start = performance.now();
    while (times.length < 10 || (times.length < calls && performance.now() - start < seconds * 1000)) {
        const begin = performance.now();
        const result = once();
        times.push(performance.now() - begin);
        result.dispose();
    }
    const last = once();
    await settle(last);
    last.dispose();
    const begin = performance.now();
    for (let k = 0; k < count - 1; k++) {
        once().dispose();
    }
    const final = once();
    await settle(final);
    final.dispose();
    return { "callUs": round(median(times) * 1000), "throughputUs": round(((performance.now() - begin) / count) * 1000) };
}

// The first call of a new shape, in ms, its work done.
async function first(once) {
    const begin = performance.now();
    const result = once();
    await settle(result);
    result.dispose();
    return Math.round((performance.now() - begin) * 1000) / 1000;
}

let seed = 1;
function tensorOf(shape) {
    const size = shape.reduce((product, length) => product * length, 1);
    const values = new Float32Array(size);
    for (let index = 0; index < size; index++) {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        values[index] = seed / 2147483648 - 0.5;
    }
    return tf.tensor(values, shape);
}

emit({ "case": "version", "version": tf.version.tfjs });
const CASES = [
    ["exp", [1, 1000, 1000000], (x) => tf.exp(x)],
    ["add", [1, 1000, 1000000], (x, y) => tf.add(x, y)],
    ["mul by a number", [1000], (x) => tf.mul(x, 0.5)],
    ["reduceSum", [1000000], (x) => tf.sum(x)]
];
for (const [label, sizes, call] of CASES) {
    for (const size of sizes) {
        const x = tensorOf([size]);
        const y = tensorOf([size]);
        emit({ "case": label, size, "firstMs": await first(() => call(x, y)), ...(await timed(() => call(x, y))) });
        x.dispose();
        y.dispose();
    }
}
{
    const a = tensorOf([1000, 1000]);
    const b = tensorOf([1000, 1000]);
    const options = { "calls": 10, "count": backend === "cpu" ? 3 : 50 };
    emit({ "case": "matmul", "size": 1000000, "firstMs": await first(() => tf.matMul(a, b)), ...(await timed(() => tf.matMul(a, b), options)) });
    a.dispose();
    b.dispose();
}
{
    const firsts = [];
    for (let k = 1; k <= 5; k++) {
        const x = tensorOf([1000 + 7 * k]);
        firsts.push(await first(() => tf.exp(x)));
        x.dispose();
    }
    emit({ "case": "exp, a new shape each call", "firstMs": firsts });
}
for (const size of [1000, 1000000]) {
    const x = tensorOf([size]);
    const chain = () => tf.tidy(() => {
        let y = x;
        for (let k = 0; k < 5; k++) {
            y = tf.add(tf.mul(y, 0.5), 1);
        }
        return y;
    });
    emit({ "case": "10 element-wise ops", size, "eager": await timed(chain, { "calls": quick ? 10 : 100, "count": quick ? 10 : 100 }) });
    x.dispose();
}
{
    const x = tensorOf([1000]);
    const times = [];
    for (let k = 0; k < (quick ? 30 : 300); k++) {
        const begin = performance.now();
        const y = tf.exp(x);
        await y.data();
        y.dispose();
        times.push(performance.now() - begin);
    }
    emit({ "case": "exp and data()", "size": 1000, "callUs": round(median(times.slice(5)) * 1000) });
    x.dispose();
}
{
    const shape = [1, 4, 64, 64];
    const [latents, noise, wanted] = [tensorOf(shape), tensorOf(shape), tensorOf(shape)];
    const [now, then] = [0.6, 0.7];
    const ddim = () => tf.tidy(() => {
        const guided = tf.add(noise, tf.mul(tf.sub(wanted, noise), 7.5));
        const clean = tf.div(tf.sub(latents, tf.mul(Math.sqrt(1 - now), guided)), Math.sqrt(now));
        return tf.add(tf.mul(Math.sqrt(then), clean), tf.mul(Math.sqrt(1 - then), guided));
    });
    emit({ "case": "DDIM step", "size": 16384, "eager": await timed(ddim, { "calls": quick ? 10 : 100, "count": quick ? 10 : 100 }) });
    [latents, noise, wanted].forEach((tensor) => tensor.dispose());
}
