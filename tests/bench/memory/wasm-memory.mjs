// The "wasm" backend beyond one WebAssembly memory (4 GiB): a device whose values do not fit one
// has several (src/backend/wasm/memories.js), and a kernel in WebAssembly whose operands are in
// more than one has them copied together for its call (together.js). Two measurements:
//
// - "large": a made-up network with more than 4 GiB of float32 weights (Dense layers of 16,384
//   units, 1 GiB each) predicts: how long it takes to build and to predict, how many memories the
//   resource has, and what was copied between them.
// - "cost": what the copies cost. A small language model (GPT-2's layers at a width of 256) trains
//   on a resource of one memory and on one whose memories are made small, so that its values are
//   in many: a step's time on each, and the bytes copied a step. The results are the same bit
//   for bit, which tests/unit/backends/wasm-memories.test.js checks.
//
//   node tests/bench/memory/wasm-memory.mjs                  both
//   node tests/bench/memory/wasm-memory.mjs --only large     one of them ("large", "cost")
//   node tests/bench/memory/wasm-memory.mjs --threads 8      threads of the resource (default 8)
//   node tests/bench/memory/wasm-memory.mjs --weights 5      "large": GiB of weights (default 5)
//   node tests/bench/memory/wasm-memory.mjs --megabytes 128  "cost": the size of the small memories (default 128;
//                                                     a kernel's operands must fit one together)
//   node tests/bench/memory/wasm-memory.mjs --runs 5         steps and predictions timed (default 5)
//
// "large" needs about twice its weights of free memory. It uses the sources (src/).

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/registry.js";
import { setMemoryPages } from "../../../src/backend/wasm/memory.js";
import { MOVED } from "../../../src/backend/wasm/together.js";

const L = gw.layers;

function parse(argv) {
    const options = { "only": null, "threads": 8, "weights": 5, "megabytes": 128, "runs": 5 };
    for (let index = 0; index < argv.length; index += 2) {
        const name = argv[index].replace(/^--/, "");
        if (!(name in options) || argv[index + 1] === undefined) {
            throw new Error(`Unknown option ${argv[index]}. See the comment at the top of this file.`);
        }
        options[name] = name === "only" ? argv[index + 1] : Number(argv[index + 1]);
    }
    return options;
}

async function timed(run) {
    const start = performance.now();
    await run();
    return performance.now() - start;
}

const median = (times) => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];
const megabytes = (bytes) => `${(bytes / 2 ** 20).toFixed(0)} MB`;
const seconds = (milliseconds) => `${(milliseconds / 1000).toFixed(2)} s`;

// What was copied between memories while `run()` ran: { calls, bytes }.
async function movedDuring(run) {
    const before = { ...MOVED };
    await run();
    return { "calls": MOVED.calls - before.calls, "bytes": MOVED.bytes - before.bytes };
}

// Dense layers of 16,384 units with relu, 1 GiB of weights each, as many as `gigabytes`.
function largeModel(resource, gigabytes) {
    const input = new L.Input({ "shape": [16384] });
    let x = input;
    for (let layer = 0; layer < gigabytes; layer++) {
        x = new L.Dense({ "units": 16384, "activation": "relu", "kernelInitializer": new gw.initializers.Constant({ "value": 1 / 16384 }) }).connect(x);
    }
    // It only predicts: the loss is what create() asks for, and an optimizer's state is made
    // when it first runs.
    return gw.model.create({ "inputs": [input], "outputs": [x], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01 }), "resources": [resource] });
}

async function large(options) {
    const resource = await gw.backend.addResource({ "backend": "wasm", "options": { "threads": options.threads } });
    const { device } = getResource(resource);
    console.log(`large: ${options.weights} Dense layers of 16,384 units on "wasm", ${options.threads} threads, batch 4:`);
    try {
        let model;
        const build = await timed(async () => {
            model = await largeModel(resource, options.weights);
        });
        console.log(`  ${(model.summary().parameters / 1e6).toFixed(0)} M parameters (${megabytes(model.summary().parameters * 4)} of float32); built in ${seconds(build)}`);
        const input = new gw.data.Tensor(Float32Array.from({ "length": 4 * 16384 }, (_, index) => Math.sin(index)), [4, 16384]);
        let sum = 0;
        const predict = async () => {
            const result = await model.predict(input);
            sum = (await result.data()).reduce((a, b) => a + b, 0);
            result.dispose();
        };
        const first = await timed(predict);
        const times = [];
        const moved = await movedDuring(async () => {
            for (let run = 0; run < options.runs; run++) {
                times.push(await timed(predict));
            }
        });
        console.log(`  predicting: first ${seconds(first)} (the weights are made), then ${median(times).toFixed(1)} ms a batch; the results' sum ${sum}`);
        console.log(`  the resource holds ${megabytes(gw.memory().bytes[resource])} in ${device.memoryCount} memories; a prediction copied ${megabytes(moved.bytes / options.runs)} between them, for ${moved.calls / options.runs} kernels`);
        input.dispose();
        await model.dispose();
    } catch (error) {
        console.log(`  failed: ${error.message.slice(0, 600)}${error.cause ? ` (${error.cause.message})` : ""}`);
    } finally {
        await gw.backend.removeResource(resource);
    }
}

// GPT-2's layers at a width of 256: 4 blocks of 4 heads on 256 tokens of 8,000, the scores from
// the table of the tokens (tied).
function languageModel(resource) {
    const [context, width, heads, vocabulary] = [256, 256, 4, 8000];
    const normalized = (x) => new L.LayerNormalization({ "epsilon": 1e-5 }).connect(x);
    const input = new L.Input({ "shape": [context], "dtype": "int32" });
    const tokens = new L.Embedding({ "inputDim": vocabulary, "outputDim": width });
    let x = new L.PositionEmbedding().connect(tokens.connect(input));
    for (let block = 0; block < 4; block++) {
        const attended = new L.MultiHeadAttention({ heads, "keyDim": width / heads, "causal": true }).connect(normalized(x));
        x = new L.Add().connect(x, attended);
        const hidden = new L.Dense({ "units": 4 * width, "activation": "gelu" }).connect(normalized(x));
        x = new L.Add().connect(x, new L.Dense({ "units": width }).connect(hidden));
    }
    const scores = new L.Dense({ "units": vocabulary, "tiedTo": tokens, "useBias": false }).connect(normalized(x));
    return gw.model.create({
        "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.0001 }), "resources": [resource]
    });
}

function tokens(index) {
    const made = Int32Array.from({ "length": 257 }, (_, k) => ((index + k) * 7919 + 13) % 8000);
    return { "x": new gw.data.Tensor(made.slice(0, 256), [256], { "dtype": "int32" }), "y": new gw.data.Tensor(made.slice(1), [256], { "dtype": "int32" }) };
}

// The language model's training steps (batch 4) on a resource: their median time, the bytes copied
// a step, the memories and what they hold.
async function steps(resource, options) {
    const model = await languageModel(resource);
    const dataset = new gw.data.Dataset(async (index) => tokens(index), { "batch": 4 });
    dataset.add(0, 1, 2, 3);
    await model.fit(dataset, { "epochs": 2 });
    const times = [];
    const moved = await movedDuring(async () => {
        for (let run = 0; run < options.runs; run++) {
            times.push(await timed(() => model.fit(dataset, { "epochs": 1 })));
        }
    });
    const result = { "ms": median(times), "moved": moved.bytes / options.runs, "calls": moved.calls / options.runs, "memories": getResource(resource).device.memoryCount, "held": gw.memory().bytes[resource] };
    dataset.dispose();
    await model.dispose();
    return result;
}

async function cost(options) {
    const one = await gw.backend.addResource({ "backend": "wasm", "options": { "threads": options.threads } });
    setMemoryPages(options.megabytes * 16);
    const several = await gw.backend.addResource({ "backend": "wasm", "options": { "threads": options.threads } });
    setMemoryPages();
    console.log(`cost: a language model of 4 blocks, width 256, 256 tokens, batch 4, on "wasm", ${options.threads} threads (a training step, the median of ${options.runs}, three rounds):`);
    for (let round = 0; round < 3; round++) {
        const whole = await steps(one, options);
        const parts = await steps(several, options);
        console.log(`  one memory ${whole.ms.toFixed(1)} ms (holding ${megabytes(whole.held)}); ${parts.memories} memories of ${options.megabytes} MB ${parts.ms.toFixed(1)} ms, ${megabytes(parts.moved)} copied a step for ${parts.calls} kernels (${(100 * (parts.ms / whole.ms - 1)).toFixed(1)}%)`);
    }
    await gw.backend.removeResource(one);
    await gw.backend.removeResource(several);
}

const options = parse(process.argv.slice(2));
if (options.only !== "cost") {
    await large(options);
}
if (options.only !== "large") {
    await cost(options);
}
