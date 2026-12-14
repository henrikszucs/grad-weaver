// A "wasm" resource whose values are in several WebAssembly memories, in a page, from the sources:
// one memory ends at 4 GiB, so a device that needs more has several (src/backend/wasm/memories.js),
// and a kernel in WebAssembly whose operands are in more than one gets them in one for its call
// (together.js). The page makes the memories small (setMemoryPages()), so that a small language
// model needs several, and trains it on a resource of one memory and on such resources, on one
// thread and on three, whose workers the page's main thread waits for asynchronously: all train
// alike, bit for bit. Leaves { ok, losses } or { error } in window.outcome for
// tests/browser/browser.test.js.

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
    const trained = await model(resource);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": 8 });
    dataset.add(...Array.from({ "length": 16 }, (_, index) => index));
    const logs = await trained.fit(dataset, { "epochs": 3 });
    const memories = getResource(resource).device.memoryCount;
    if ((memories > 1) !== (pages !== undefined) || (MOVED.calls > before) !== (pages !== undefined)) {
        throw new Error(`A resource of memories of ${pages ?? 65536} pages has ${memories}, and ${MOVED.calls - before} kernels' operands were brought together.`);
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
            "several memories, 3 threads": await train(3, 6)
        };
        document.getElementById("log").textContent = Object.entries(losses).map(([name, values]) => `${name}: ${values.join(", ")}`).join("\n");
        const [first, ...others] = Object.values(losses);
        return { "ok": others.every((values) => values.every((loss, epoch) => Object.is(loss, first[epoch]))), losses };
    } catch (error) {
        return { "error": String(error?.stack ?? error) };
    }
})();
