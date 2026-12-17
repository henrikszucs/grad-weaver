// Times writing one token with a model of shakespeare's shape (two Transformer blocks of width 64,
// four heads, 65 characters) at contexts of 64 and 256: by predict() on the whole context, as
// before generation had a cache, and by a step of the decoding pass (generation: true), whose
// attention reads the cached keys and values. Also the prompt: a full context fed at once (one
// inference pass) beside token by token. Done-when of step 8 of
// docs/plans/done/2026-12-10-training-essentials.md: at 256 on "wasm", a token takes at most a fifth.
//
//   node tests/bench/inference/generation.mjs                      "js" and "wasm", 1 thread
//   node tests/bench/inference/generation.mjs --backends wasm      these backends (comma-separated)
//   node tests/bench/inference/generation.mjs --threads 8          threads of the CPU backends
//   node tests/bench/inference/generation.mjs --contexts 64,512    these contexts
//   node tests/bench/inference/generation.mjs --runs 40            tokens timed per case (default 20), the median
//   node tests/bench/inference/generation.mjs --backends webgpu --api opengl
//                                                        WebGPU through OpenGL (in WSL, with
//                                                        GALLIUM_DRIVER=d3d12: the GPU's)
//
// It uses the sources (src/).

import gw from "../../../src/index.js";

const WIDTH = 64;
const CHARACTERS = 65;

function parse(argv) {
    const options = { "backends": ["js", "wasm"], "threads": 1, "contexts": [64, 256], "runs": 20, "api": undefined };
    for (let index = 0; index < argv.length; index += 2) {
        const [name, value] = [argv[index], argv[index + 1]];
        if (name === "--backends") {
            options.backends = value.split(",");
        } else if (name === "--threads") {
            options.threads = Number(value);
        } else if (name === "--contexts") {
            options.contexts = value.split(",").map(Number);
        } else if (name === "--api") {
            options.api = value;
        } else if (name === "--runs") {
            options.runs = Number(value);
        } else {
            throw new Error(`Unknown option ${name}. See the comment at the top of this file.`);
        }
    }
    return options;
}

// Shakespeare's network (examples/nlp/shakespeare/main.mjs) at a context of `context`.
function network(context, resource) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [context], "dtype": "int32" });
    let x = new L.PositionEmbedding().connect(new L.Embedding({ "inputDim": CHARACTERS, "outputDim": WIDTH }).connect(input));
    for (let block = 0; block < 2; block++) {
        const attended = new L.MultiHeadAttention({ "heads": 4, "keyDim": WIDTH / 4, "causal": true }).connect(new L.LayerNormalization().connect(x));
        x = new L.Add().connect(x, attended);
        const hidden = new L.Dense({ "units": 4 * WIDTH, "activation": "gelu" }).connect(new L.LayerNormalization().connect(x));
        x = new L.Add().connect(x, new L.Dense({ "units": WIDTH }).connect(hidden));
    }
    const scores = new L.Dense({ "units": CHARACTERS }).connect(new L.LayerNormalization().connect(x));
    return gw.model.create({
        "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam(), "generation": true, "resources": [resource]
    });
}

// The median of `times`, in milliseconds, without the first two (a warm-up).
const median = (times) => times.slice(2).sort((a, b) => a - b)[Math.floor((times.length - 2) / 2)];

// The times of `runs` + 2 calls of `run`, which resolves to the time it measured itself.
async function timesOf(run, runs) {
    const times = [];
    for (let index = 0; index < runs + 2; index++) {
        times.push(await run());
    }
    return times;
}

// The time `run` takes.
async function timed(run) {
    const start = performance.now();
    await run();
    return performance.now() - start;
}

const options = parse(process.argv.slice(2));
const tokens = (count) => Array.from({ "length": count }, (_, index) => (index * 7) % CHARACTERS);
console.log(`threads: ${options.threads}; medians, in milliseconds`);
console.log("backend  context  predict()  decode  speed-up  prompt at once  token by token");
for (const backend of options.backends) {
    const cpu = backend === "js" || backend === "wasm";
    const resource = await gw.backend.addResource({ backend, "options": cpu ? { "threads": options.threads } : { "api": options.api } });
    for (const context of options.contexts) {
        const model = await network(context, resource);
        // Before a cache: the whole context through every layer, for the scores of its last step.
        const window = new gw.data.Tensor(tokens(context), [1, context], { "dtype": "int32" });
        const whole = median(await timesOf(() => timed(async () => (await model.predict(window)).dispose()), options.runs));
        window.dispose();
        // With one: a step at the context's last position, the steps before it in the cache (fed
        // at once, not timed).
        const decoder = model.decoder();
        const decode = median(await timesOf(async () => {
            await decoder.reset();
            (await decoder.feed(tokens(context - 1))).dispose();
            return timed(async () => (await decoder.feed([5])).dispose());
        }, options.runs));
        // A prompt of the whole context: one inference pass, and one step at a time.
        const few = Math.max(1, Math.floor(options.runs / 10));
        const prompt = median(await timesOf(async () => {
            await decoder.reset();
            return timed(async () => (await decoder.feed(tokens(context))).dispose());
        }, few));
        const stepwise = median(await timesOf(async () => {
            await decoder.reset();
            return timed(async () => {
                for (const token of tokens(context)) {
                    (await decoder.feed([token])).dispose();
                }
            });
        }, few));
        await decoder.dispose();
        console.log([backend.padEnd(7), String(context).padStart(7), whole.toFixed(2).padStart(9), decode.toFixed(2).padStart(7),
            `${(whole / decode).toFixed(1)}x`.padStart(8), prompt.toFixed(2).padStart(14), stepwise.toFixed(2).padStart(14)].join("  "));
        await model.dispose();
    }
    await gw.backend.removeResource(resource);
}
