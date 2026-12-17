// The page of browser-wasm-memory.mjs: what the engine gives of memory (limits()), and the
// "wasm" backend, from the sources, with more than one memory can hold: a network of several
// GiB of weights in several WebAssembly memories of a real 4 GiB (large()), and one with a
// single weight larger than a memory (value()). Each returns what it measured, or the error the
// library gave, { error }: the name and message a user would see.

import gw from "/src/index.js";
import { getResource } from "/src/backend/registry.js";
import { MOVED } from "/src/backend/wasm/together.js";

const L = gw.layers;
const GIB = 2 ** 30;
const UNITS = 16384;

const failure = (error) => ({ "error": `${error?.name ?? "Error"}: ${String(error?.message ?? error).slice(0, 400)}${error?.cause ? ` (cause: ${String(error.cause.message ?? error.cause).slice(0, 200)})` : ""}` });

// The largest of `sizes` (GiB, ascending) that `make(bytes)` makes, as text; each is let go at once.
function largest(sizes, make) {
    let most = null;
    let why = "";
    for (const size of sizes) {
        try {
            make(size * GIB);
            most = size;
        } catch (error) {
            why = `; ${size} GiB: ${error.name}: ${String(error.message).slice(0, 120)}`;
            break;
        }
    }
    return `${most === null ? "none" : `${most} GiB`}${why}`;
}

/** What the engine gives: buffers, typed arrays and WebAssembly memories, by size. */
window.limits = () => {
    const sizes = [2, 4, 6, 8, 12, 16, 32];
    const memory = (shared) => () => {
        const made = new WebAssembly.Memory({ "initial": 1, "maximum": 65536, shared });
        made.grow(65535);
        return made.buffer.byteLength;
    };
    const attempt = (run) => {
        try {
            return String(run());
        } catch (error) {
            return `${error.name}: ${String(error.message).slice(0, 120)}`;
        }
    };
    return {
        "isolated": globalThis.crossOriginIsolated === true,
        "ArrayBuffer": largest(sizes, (bytes) => new ArrayBuffer(bytes)),
        "SharedArrayBuffer": largest(sizes, (bytes) => new SharedArrayBuffer(bytes)),
        "Float32Array": largest(sizes, (bytes) => new Float32Array(new ArrayBuffer(bytes))),
        "a memory grown to 4 GiB": attempt(memory(false)),
        "a shared memory grown to 4 GiB": attempt(memory(true)),
        "memory64": attempt(() => new WebAssembly.Memory({ "address": "i64", "initial": 1n, "maximum": 2n }).buffer.byteLength > 0)
    };
};

async function timed(run) {
    const start = performance.now();
    await run();
    return (performance.now() - start) / 1000;
}

// What `run(resource)` returns on a "wasm" resource of `threads` threads ({ first, later, ... }:
// the seconds of `predict`'s first call and of its second), with what the resource holds, its
// memories, and what the second call copied between them and computed in JavaScript.
async function onWasm(threads, run) {
    let resource = null;
    try {
        resource = await gw.backend.addResource({ "backend": "wasm", "options": { threads } });
        const { before, ...result } = await run(resource);
        return {
            ...result, "heldMB": Math.round(gw.memory().bytes[resource] / 2 ** 20), "memories": getResource(resource).device.memoryCount,
            "copiedMB": Math.round((MOVED.bytes - before.bytes) / 2 ** 20), "inJavaScript": MOVED.apart - before.apart
        };
    } catch (error) {
        return failure(error);
    } finally {
        if (resource !== null) {
            await gw.backend.removeResource(resource).catch(() => {});
        }
    }
}

/** tests/bench/memory/wasm-memory.mjs's "large": `weights` Dense layers of 16,384 units (1 GiB each) predict a batch of 4. */
window.large = ({ weights, threads }) => onWasm(threads, async (resource) => {
    const input = new L.Input({ "shape": [UNITS] });
    let x = input;
    for (let layer = 0; layer < weights; layer++) {
        x = new L.Dense({ "units": UNITS, "activation": "relu", "kernelInitializer": new gw.initializers.Constant({ "value": 1 / UNITS }) }).connect(x);
    }
    const model = await gw.model.create({ "inputs": [input], "outputs": [x], "resources": [resource] });
    const batch = new gw.data.Tensor(Float32Array.from({ "length": 4 * UNITS }, (_, index) => Math.sin(index)), [4, UNITS]);
    let sum = 0;
    const predict = async () => {
        const result = await model.predict(batch);
        sum = (await result.data()).reduce((a, b) => a + b, 0);
        result.dispose();
    };
    const first = await timed(predict);
    const before = { ...MOVED };
    const later = await timed(predict);
    return { first, later, before, sum };
});

/** tests/bench/memory/wasm-value.mjs's network: a Dense kernel of `inputs` x 16,384 predicts a batch of 2. */
window.value = ({ inputs, threads }) => onWasm(threads, async (resource) => {
    const input = new L.Input({ "shape": [inputs] });
    const hidden = new L.Dense({ "units": UNITS, "activation": "relu", "kernelInitializer": new gw.initializers.Constant({ "value": 1 / UNITS }) }).connect(input);
    const output = new L.Dense({ "units": 4, "kernelInitializer": new gw.initializers.Constant({ "value": 1 / 128 }) }).connect(hidden);
    const model = await gw.model.create({ "inputs": [input], "outputs": [output], "resources": [resource] });
    const batch = new gw.data.Tensor(Float32Array.from({ "length": 2 * inputs }, (_, index) => Math.sin(index)), [2, inputs]);
    let scores = "";
    const predict = async () => {
        const result = await model.predict(batch);
        scores = Array.from(await result.data()).join(" ");
        result.dispose();
    };
    const first = await timed(predict);
    const before = { ...MOVED };
    const later = await timed(predict);
    return { first, later, before, scores };
});

window.ready = true;
