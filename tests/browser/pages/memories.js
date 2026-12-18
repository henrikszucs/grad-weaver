// A "wasm" resource whose values are in several WebAssembly memories, in a page, from the sources:
// one memory ends at 4 GiB, so a device that needs more has several (src/backend/wasm/memories.js),
// and a kernel in WebAssembly whose operands are in more than one gets them in one for its call
// (together.js). The page makes the memories small (setMemoryPages()), so that a small language
// model needs several, and trains it on a resource of one memory and on such resources, on one
// thread and on three, whose workers the page's main thread waits for asynchronously; and with
// memories of one page, smaller than the model's largest values, which then have buffers of
// their own outside the memories (outside.js), the kernels that touch them computed in
// JavaScript: all train alike, bit for bit. Leaves { ok, losses } or { error } in window.outcome
// for tests/browser/browser.test.js.

import gw from "/src/index.js";
import { getResource } from "/src/backend/registry.js";
import { setMemoryPages } from "/src/backend/wasm/memory.js";
import { MOVED } from "/src/backend/wasm/together.js";

const L = gw.layers;

// A table of tokens, positions, attention, layer normalization, Dense, the scores from the table.
function model(resource) {
    const seeded = (seed) => new gw.initializers.GlorotUniform({ seed });
    const input = new L.Input({ "shape": [24], "dtype": "int32" });
    const tokens = new L.Embedding({ "inputDim": 61, "outputDim": 32, "embeddingsInitializer": new gw.initializers.RandomUniform({ "seed": 1 }) });
    let x = tokens.connect(input);
    const attended = new L.MultiHeadAttention({ "heads": 4, "keyDim": 8, "causal": true, "kernelInitializer": seeded(2) }).connect(new L.LayerNormalization().connect(x));
    x = new L.Add().connect(x, attended);
    const hidden = new L.Dense({ "units": 64, "activation": "gelu", "kernelInitializer": seeded(3) }).connect(new L.LayerNormalization().connect(x));
    x = new L.Add().connect(x, new L.Dense({ "units": 32, "kernelInitializer": seeded(4) }).connect(hidden));
    const scores = new L.Dense({ "units": 61, "tiedTo": tokens, "useBias": false }).connect(x);
    return gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 }), "resources": [resource] });
}

function sample(index) {
    const made = Int32Array.from({ "length": 25 }, (_, k) => (index * 31 + k * 7 + 3) % 61);
    return { "x": new gw.data.Tensor(made.slice(0, 24), [24], { "dtype": "int32" }), "y": new gw.data.Tensor(made.slice(1), [24], { "dtype": "int32" }) };
}

// The training losses of three epochs on a resource of `threads` threads whose memories hold at
// most `pages` pages (undefined: 4 GiB), which must make it a resource of several memories or not.
async function train(threads, pages) {
    setMemoryPages(pages);
    const resource = await gw.backend.addResource({ "backend": "wasm", "options": { threads } });
    setMemoryPages();
    const before = MOVED.calls;
    const apart = MOVED.apart;
    const trained = await model(resource);
    // A batch of 16: the hidden layer's values are 98 KiB, more than a memory of one page.
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": 16 });
    dataset.add(...Array.from({ "length": 32 }, (_, index) => index));
    const logs = await trained.fit(dataset, { "epochs": 3 });
    const memories = getResource(resource).device.memoryCount;
    if ((memories > 1) !== (pages !== undefined) || (MOVED.calls > before) !== (pages !== undefined)) {
        throw new Error(`A resource of memories of ${pages ?? 65536} pages has ${memories}, and ${MOVED.calls - before} kernels' operands were brought together.`);
    }
    // (With 6 pages some kernels' operands are more than a memory together, and are too.)
    if (pages === 1 ? MOVED.apart === apart : (pages === undefined && MOVED.apart > apart)) {
        throw new Error(`On a resource of memories of ${pages ?? 65536} pages, ${MOVED.apart - apart} kernels were computed in JavaScript for want of one memory.`);
    }
    dataset.dispose();
    await trained.dispose();
    await gw.backend.removeResource(resource);
    return logs.map((log) => log.losses.train[0]);
}

window.outcome = (async () => {
    try {
        if (!globalThis.crossOriginIsolated) {
            throw new Error("The page is not cross-origin isolated, which SharedArrayBuffer needs.");
        }
        // 6 pages are 384 KiB: the model's steps and weights need a few times that.
        const losses = {
            "one memory, 1 thread": await train(1),
            "several memories, 1 thread": await train(1, 6),
            "several memories, 3 threads": await train(3, 6),
            "values larger than a memory, 1 thread": await train(1, 1),
            "values larger than a memory, 3 threads": await train(3, 1)
        };
        document.getElementById("log").textContent = Object.entries(losses).map(([name, values]) => `${name}: ${values.join(", ")}`).join("\n");
        const [first, ...others] = Object.values(losses);
        return { "ok": others.every((values) => values.every((loss, epoch) => Object.is(loss, first[epoch]))), losses };
    } catch (error) {
        // The message and the stack: WebKit's stack does not hold the message.
        return { "error": `${error}\n${error?.stack ?? ""}` };
    }
})();
