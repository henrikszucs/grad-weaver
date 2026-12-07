// Shakespeare with an LSTM: the same task as main.mjs, learning to write in the style of
// Shakespeare's plays one character at a time, with the network that language models used before
// the Transformer. An LSTM reads the characters one after another and keeps a memory of what it
// has read: learned gates decide, at every character, what to forget, what to add and what to
// pass on. Shows characters as an Embedding, an LSTM that gives its output at every position
// (returnSequences), a loss at every position with class numbers as targets, and writing new text
// with the trained network. Compare it with main.mjs: the same data, a different way of reading.
//
// Run it:  node examples/nlp/shakespeare/lstm.mjs
//
// The plays come from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if they are missing, loadTinyShakespeare() downloads them (1.1 MB).

import gw from "gradweaver";
import { loadTinyShakespeare } from "../../../datasets/index.mjs";

const { text } = await loadTinyShakespeare();
const characters = [...new Set(text)].sort();
console.log(`${text.length} characters of plays, ${characters.length} different ones`);

// "auto" picks the fastest backend this machine has: WebGPU if there is a GPU (in Node, with
// the "webgpu" package installed), the CPU otherwise ("wasm", in WebAssembly).
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Training on "${backend}"`);
const onCpu = backend === "wasm" || backend === "js";

// The network reads this many characters at once, and guesses after each of them the next one.
const CONTEXT = 64;
// The size of the LSTM's memory and of its output at each position.
const UNITS = 128;
// The CPU reads fewer windows of the text, as main.mjs does there.
const windowCount = onCpu ? 6000 : 40000;
const epochs = onCpu ? 2 : 3;
const batchSize = onCpu ? 32 : 64;

// Random numbers from a seed (the mulberry32 generator), so that every run is the same.
function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
const random = randomNumbers(7);

// --- From text to numbers ---------------------------------------------------------------------

// Each character gets a number, its place in `characters`; the plays become a row of numbers.
const numberOf = Object.fromEntries(characters.map((character, index) => [character, index]));
const encoded = Int32Array.from(text, (character) => numberOf[character]);

// The first 90% of the plays to learn from, the last 10% to measure with.
const split = Math.floor(text.length * 0.9);

// A sample is a window of CONTEXT characters, and its answers are the same window moved on by one
// character: at every position, the number of the character that comes next.
function windowAt(start) {
    return {
        "x": new gw.data.Tensor(encoded.slice(start, start + CONTEXT), [CONTEXT], { "dtype": "int32" }),
        "y": new gw.data.Tensor(encoded.slice(start + 1, start + CONTEXT + 1), [CONTEXT], { "dtype": "int32" })
    };
}

const training = new gw.data.Dataset(async (start) => windowAt(start), { "batch": batchSize, "shuffle": true, "seed": 1 });
for (let i = 0; i < windowCount; i++) {
    training.add(Math.floor(random() * (split - CONTEXT - 1)));
}
const measuring = new gw.data.Dataset(async (start) => windowAt(start), { "batch": 100 });
for (let i = 0; i < 400; i++) {
    measuring.add(split + Math.floor(random() * (text.length - split - CONTEXT - 1)));
}

// --- The network ------------------------------------------------------------------------------

// Each character becomes a vector of 64 numbers. No position embedding: the LSTM reads the
// characters in order, so it knows which came first. At every position it combines the character
// with its memory of the ones before, and gives an output of UNITS numbers there
// (returnSequences); a Dense layer turns each into a score for every character.
const input = new gw.layers.Input({ "shape": [CONTEXT], "dtype": "int32" });
const characterVectors = new gw.layers.Embedding({ "inputDim": characters.length, "outputDim": 64 }).connect(input);
const read = new gw.layers.LSTM({ "units": UNITS, "returnSequences": true }).connect(characterVectors);
const scores = new gw.layers.Dense({ "units": characters.length }).connect(read);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.SparseCategoricalAccuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.005 }),
    "resources": [resource]
});

// --- Writing ----------------------------------------------------------------------------------

// Writes `length` characters after `start` (at least CONTEXT characters long), as main.mjs does:
// the scores at the last position are for the next character, drawn with softmax probabilities
// of the scores divided by the temperature.
async function write(start, length, temperature) {
    let written = start;
    for (let i = 0; i < length; i++) {
        const window = Int32Array.from(written.slice(-CONTEXT), (character) => numberOf[character]);
        using batch = new gw.data.Tensor(window, [1, CONTEXT], { "dtype": "int32" });
        using output = await model.predict(batch);
        const last = Array.from((await output.data()).subarray((CONTEXT - 1) * characters.length), (score) => score / temperature);
        const largest = Math.max(...last);
        const chances = last.map((score) => Math.exp(score - largest));
        let point = random() * chances.reduce((a, b) => a + b, 0);
        let next = 0;
        while (next < chances.length - 1 && point >= chances[next]) {
            point -= chances[next];
            next++;
        }
        written += characters[next];
    }
    return written.slice(start.length);
}

// --- Train, and write ------------------------------------------------------------------------

// The LSTM's steps run one after another: each needs the memory the step before left. Attention
// (main.mjs) looks at all positions at once, which is why it trains faster on a GPU, and why
// Transformers took over from LSTMs.
const start = performance.now();
await model.fit(training, {
    epochs,
    "validationData": measuring,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            const seconds = (performance.now() - start) / 1000;
            const percent = (value) => `${(value * 100).toFixed(1)}%`;
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, on later scenes ${logs.losses.val[0].toFixed(3)} (accuracy ${percent(logs.metrics.val[0])}) (${seconds.toFixed(0)} s)`);
        }
    }
});

const prompt = text.slice(split, split + CONTEXT);
console.log(`\nThe passage it continues:\n${prompt}`);
console.log(`\nWhat it writes (temperature 0.8):\n${await write(prompt, 400, 0.8)}`);

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
