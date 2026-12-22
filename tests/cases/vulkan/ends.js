// Vulkan cases: a submit's end told by the GPU's own write (src/backend/vulkan/device/waits.js;
// docs/plans/done/2026-12-22-vulkan-time-between-kernels.md, step 3). Reads resolve once the GPU
// has written their submit's number into a word of host memory, after a barrier that orders the
// write after the submit's work and makes what it wrote available to the host: outside what Vulkan
// promises (the host's reads after a wait on a semaphore or a fence), so the cases read results the
// moment the word has the number, many times, where a value read before it had arrived would be the
// one before: buffers written and read back with other values each time, in shared staging memory
// and in a block of its own, and 32 read at once behind a kernel that keeps the GPU busy, their
// words coming a few µs apart while the waits for the others are checked (a wait judged before and
// after the word moved was lost, and its read never resolved: the conformance sweep, 8 builds at
// once, hung so); and predictions of a Transformer of shakespeare's shape, of one sample and of a
// batch, other tokens each time, beside the same predictions whose reads wait for the semaphore
// (the device's endsByWord false). Run in Node by tests/vulkan/vulkan-ends.test.js, in Deno and Bun
// by tests/vulkan/vulkan-runtimes.test.js; like the other GPU cases, nothing of Node is used here.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { caseList, check } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const VULKAN = { "backend": "vulkan", "options": {} };

// Shakespeare's Transformer (tests/bench/shared/workloads.mjs): a context of 64 characters of 65,
// a width of 64, 4 heads, 2 blocks.
const CONTEXT = 64;
const VOCABULARY = 65;
const WIDTH = 64;
const HEADS = 4;
const BLOCKS = 2;

// Where `actual` differs from `expected` first ("" where nowhere), for a check's message.
function firstDifference(actual, expected) {
    if (actual.length !== expected.length) {
        return `${actual.length} values where ${expected.length} were expected`;
    }
    const at = actual.findIndex((value, k) => !Object.is(value, expected[k]));
    return at === -1 ? "" : `at ${at} of ${actual.length}, ${actual[at]} where ${expected[at]} was expected`;
}

add("a buffer written and read back many times, other values each time, reads what was written once the GPU's word has its submit's number: 200 times in shared staging memory, 8 in a block of its own", async () => {
    await onResource(VULKAN, async (resource) => {
        const { device } = getResource(resource);
        check(device.endsByWord, "reads are resolved by the GPU's word");
        // 1 MiB, in a block of staging memory of 32 MiB; 20 MiB, more than half of one: its own.
        for (const [count, rounds] of [[2 ** 18, 200], [5 * 2 ** 20, 8]]) {
            const buffer = device.allocate(4 * count);
            try {
                for (let round = 0; round < rounds; round++) {
                    const written = new Int32Array(count).map((_, k) => round * 1_000_003 + k);
                    device.write(buffer, written, "int32");
                    const read = device.read(buffer, "int32", count);
                    await device.submit();
                    const wrong = firstDifference(await read, written);
                    check(wrong === "", `round ${round} of ${4 * count} bytes: ${wrong}`);
                }
            } finally {
                device.free(buffer);
            }
        }
    });
});

// `promise`, or a rejection with `message` where it has not settled within `ms`.
function within(promise, ms, message) {
    let timer;
    const late = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(message)), ms);
    });
    return Promise.race([promise, late]).finally(() => clearTimeout(timer));
}

// A kernel of one workgroup that keeps the GPU busy for `steps` steps of a generator, without
// moving memory: a million take 2.2 ms on an RTX 3090, 23 ms on lavapipe.
const busySource = (steps) => [
    "@group(0) @binding(0) var<storage, read_write> out: array<u32>;",
    "@compute @workgroup_size(64)",
    "fn main(@builtin(global_invocation_id) id: vec3u) {",
    "    var x = id.x;",
    `    for (var k = 0u; k < ${steps}u; k++) {`,
    "        x = x * 1664525u + 1013904223u;",
    "    }",
    "    out[id.x] = x;",
    "}"
].join("\n");

add("reads of 32 buffers at once, each sent by a submit of its own behind a kernel that keeps the GPU busy, resolve with what was written, their words coming one by one while the waits for the others are checked: 50 rounds", async () => {
    await onResource(VULKAN, async (resource) => {
        const { device } = getResource(resource);
        const out = device.allocate(4 * 64);
        const pipeline = device.pipeline(compileWgsl(busySource(1_000_000), device.target).words);
        const count = 1024;
        const buffers = Array.from({ "length": 32 }, () => device.allocate(4 * count));
        try {
            for (let round = 0; round < 50; round++) {
                const written = buffers.map((_, b) => new Int32Array(count).fill(round * 1_000_003 + b));
                buffers.forEach((buffer, b) => device.write(buffer, written[b], "int32"));
                // The kernel outlasts the sending of all 32 reads, so that each is waited for before
                // the first ends; their words then come a few µs apart, while the waits are checked.
                device.dispatch(pipeline, new Uint8Array(BigUint64Array.of(out.address).buffer), [1, 1, 1]);
                const reads = buffers.map((buffer) => {
                    const read = device.read(buffer, "int32", count);
                    return device.submit().then(() => read);
                });
                const values = await within(Promise.all(reads), 10_000, `round ${round}: a read never resolved`);
                values.forEach((actual, b) => {
                    const wrong = firstDifference(actual, written[b]);
                    check(wrong === "", `round ${round}, buffer ${b}: ${wrong}`);
                });
            }
        } finally {
            buffers.forEach((buffer) => device.free(buffer));
            device.free(out);
        }
    });
});

// Shakespeare's Transformer on `resource`, untrained (tests/bench/shared/gradweaver.mjs builds it so).
function transformerOn(resource) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [CONTEXT], "dtype": "int32" });
    let x = new L.PositionEmbedding().connect(new L.Embedding({ "inputDim": VOCABULARY, "outputDim": WIDTH }).connect(input));
    for (let block = 0; block < BLOCKS; block++) {
        const attended = new L.MultiHeadAttention({ "heads": HEADS, "keyDim": WIDTH / HEADS, "causal": true }).connect(new L.LayerNormalization().connect(x));
        x = new L.Add().connect(x, attended);
        const hidden = new L.Dense({ "units": 4 * WIDTH, "activation": "gelu" }).connect(new L.LayerNormalization().connect(x));
        x = new L.Add().connect(x, new L.Dense({ "units": WIDTH }).connect(hidden));
    }
    const scores = new L.Dense({ "units": VOCABULARY }).connect(new L.LayerNormalization().connect(x));
    return gw.model.create({ "inputs": [input], "outputs": [scores], "resources": [resource] });
}

add("predictions of a Transformer of shakespeare's shape, read once the GPU's word has their submit's number, are those read once the semaphore tells: 64 of one sample and 16 of a batch of 16, other tokens each time", async () => {
    await onResource(VULKAN, async (resource) => {
        const { device } = getResource(resource);
        const model = await transformerOn(resource);
        // The scores of `tokens`, their reads ended by the word or by the semaphore.
        const predicted = async (tokens, byWord) => {
            device.endsByWord = byWord;
            const scores = await model.predict(tokens);
            const values = await scores.data();
            scores.dispose();
            return values;
        };
        try {
            for (const [batch, rounds] of [[1, 64], [16, 16]]) {
                for (let round = 0; round < rounds; round++) {
                    const tokens = new gw.data.Tensor(Array.from({ "length": batch * CONTEXT }, (_, k) => (k * 7 + round * 13 + batch) % VOCABULARY), [batch, CONTEXT], { "dtype": "int32" });
                    try {
                        const byWord = await predicted(tokens, true);
                        const bySemaphore = await predicted(tokens, false);
                        const wrong = firstDifference(byWord, bySemaphore);
                        check(wrong === "", `round ${round} of a batch of ${batch}: ${wrong}`);
                    } finally {
                        tokens.dispose();
                    }
                }
            }
        } finally {
            device.endsByWord = true;
            await model.dispose();
        }
    });
});
