// Shakespeare: a small Transformer, the kind of network behind GPT, learns to write in the style
// of Shakespeare's plays, one character at a time. The network of text-generation reads a fixed
// window of characters through Dense layers, which must learn each place in the window apart;
// here attention lets every position look back at all the earlier ones and take from them what
// it needs, wherever it is. Shows characters as an Embedding plus a PositionEmbedding,
// MultiHeadAttention with a causal mask, residual connections (Add) with LayerNormalization,
// Dense layers on every position at once, a loss at every position with class numbers as
// targets, AdamW with a warm-up of the learning rate, and writing new text with the trained
// network.
//
// Run it:  npm run build && node examples/nlp/shakespeare/main.mjs
//
// The plays come from the repository's datasets/ folder, which npm run dependency fills (see
// datasets/README.md); if they are missing, loadTinyShakespeare() downloads them (1.1 MB). On a
// GPU it trains in about 7 seconds. The CPU is much slower, so there it reads fewer windows of
// the text, and writes less well.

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
// The width of the vector that stands for a position, through the whole network.
const WIDTH = 64;
// On the CPU an epoch of 40,000 windows would take nearly half an hour; there the tutorial reads
// 2,000 windows twice, which takes about three minutes.
const windowCount = onCpu ? 2000 : 40000;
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

// The first 90% of the plays to learn from, the last 10% to measure with: later scenes, which
// the network never reads while it learns.
const split = Math.floor(text.length * 0.9);

// A sample is a window of CONTEXT characters, and its answers are the same window moved on by one
// character: at every position, the number of the character that comes next. So one window
// teaches CONTEXT guesses at once, each from the characters up to it. As one-hot rows (a 1 at the
// right character and 0 at the 64 others) the answers would take 65 times the memory; with a
// vocabulary of words, thousands of times.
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

// Each character becomes a vector of WIDTH numbers (an Embedding learns one per character), plus
// a vector learned for its position in the window: attention by itself does not know which
// character came first.
const input = new gw.layers.Input({ "shape": [CONTEXT], "dtype": "int32" });
const characterVectors = new gw.layers.Embedding({ "inputDim": characters.length, "outputDim": WIDTH }).connect(input);
let x = new gw.layers.PositionEmbedding().connect(characterVectors);

// Two Transformer blocks, as in GPT-2. In each, attention first: every position asks a question
// (its query), every earlier position offers an answer to it (its key) and something to take
// (its value), and each position takes a mix of the values, weighed by how well their keys fit
// its query. Four heads do that side by side, each with its own questions. "causal" lets a
// position see only itself and the positions before it: the network learns to guess what comes
// next, so it must not see it. Then a feed-forward part: two Dense layers on every position by
// itself. Each part adds its result to what came in (a residual connection), so that a block
// improves on its input instead of replacing it, and normalizes what goes into it.
for (let block = 0; block < 2; block++) {
    const attended = new gw.layers.MultiHeadAttention({ "heads": 4, "keyDim": WIDTH / 4, "causal": true })
        .connect(new gw.layers.LayerNormalization().connect(x));
    x = new gw.layers.Add().connect(x, attended);
    const hidden = new gw.layers.Dense({ "units": 4 * WIDTH, "activation": "gelu" }).connect(new gw.layers.LayerNormalization().connect(x));
    x = new gw.layers.Add().connect(x, new gw.layers.Dense({ "units": WIDTH }).connect(hidden));
}
// A score for every character at every position: [batch, CONTEXT, characters].
const scores = new gw.layers.Dense({ "units": characters.length }).connect(new gw.layers.LayerNormalization().connect(x));

// The loss is softmax cross-entropy at every position, averaged; the Sparse kinds of it and of the
// accuracy take the answers as class numbers. AdamW is Adam that also pulls every weight a little
// towards zero in each step (weight decay), which keeps them from growing without need.
// Transformers learn better when the learning rate starts small: here it rises over the first 100
// steps (a warm-up), then stays.
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
    "metrics": [new gw.metrics.SparseCategoricalAccuracy()],
    "optimizer": new gw.optimizers.AdamW({ "learningRate": (step) => 0.003 * Math.min(1, (step + 1) / 100) }),
    "resources": [resource]
});

// --- Writing ----------------------------------------------------------------------------------

// Writes `length` characters after `start` (at least CONTEXT characters long). The network reads
// the last CONTEXT characters and scores every character for each position; the scores at the
// last position are for the next character, which is drawn with softmax probabilities of the
// scores divided by the temperature: below 1 the likely characters become likelier.
async function write(start, length, temperature) {
    let written = start;
    for (let i = 0; i < length; i++) {
        const window = Int32Array.from(written.slice(-CONTEXT), (character) => numberOf[character]);
        using batch = new gw.data.Tensor(window, [1, CONTEXT], { "dtype": "int32" });
        using output = await model.predict(batch);
        const last = Array.from((await output.data()).subarray((CONTEXT - 1) * characters.length), (score) => score / temperature);
        const largest = Math.max(...last);
        const chances = last.map((score) => Math.exp(score - largest));
        // Draws a character: a random point on a line made of the chances, end to end.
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

// The accuracy is how often the highest score is the right next character. A loss of 4.2 (the
// log of 65 characters) is guessing; English letters are far from random, so the loss falls
// fast at first, while the network learns which characters are common and which pairs go
// together, and then slowly, while it learns words, names and the shape of a play.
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

// The network continues a passage of the later scenes, which it never read.
const prompt = text.slice(split, split + CONTEXT);
console.log(`\nThe passage it continues:\n${prompt}`);
console.log(`\nWhat it writes (temperature 0.8):\n${await write(prompt, 400, 0.8)}`);

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
