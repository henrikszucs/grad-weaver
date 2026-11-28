// Text generation: a network reads a text and learns to guess each character from the ones
// before it. Then it writes new text, one character at a time, each guess becoming part of
// what it reads next. Guessing a character is choosing one class out of all the characters,
// so this uses the loss for classes. Also shows how the text improves while it trains, and
// what "temperature" does.
//
// Run it:  npm run build && node examples/nlp/text-generation/main.mjs
//
// The text is in this file. A longer text (a whole book, say) gives better results, with a
// bigger network and longer training.

import gw from "gradweaver";

const TEXT = [
    "at dawn the weaver sat down at the loom. she took a red thread for the morning, a yellow",
    "thread for the noon, a blue thread for the evening and a black thread for the night. one",
    "thread over, one thread under, and the cloth grew a little longer. the children of the town",
    "came up the hill to watch. what are you weaving, they asked. i am weaving the town, said the",
    "weaver. every thread is a day, and every day is a thread. the red is for the baker, who wakes",
    "before the sun. the yellow is for the market, where the people sing and sell. the blue is for",
    "the river, where the boats come home. the black is for the sky, where the stars keep watch.",
    "the children laughed and ran down the hill. the next day they came again, and the next, and",
    "the next. each day the cloth was a little longer, and each day the children knew a little",
    "more about the town. one winter the weaver grew old and slow. so the children came up the",
    "hill and sat down at the loom. one thread over, one thread under. the red for the baker, the",
    "yellow for the market, the blue for the river, the black for the sky. and the cloth grew a",
    "little longer."
].join(" ");

// The network reads this many characters to guess the next one.
const CONTEXT = 6;

// Random numbers from a seed (the mulberry32 generator), so that every run writes the same.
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
const random = randomNumbers(9);

// --- From text to numbers -------------------------------------------------------------------

// Each character of the text gets a number: its place in this list.
const characters = [...new Set(TEXT)].sort();
console.log(`${TEXT.length} characters of text, ${characters.length} different ones`);

// One-hot: each character of the context becomes a row of numbers, with a 1 at the
// character's number and 0 everywhere else.
function encode(context) {
    const values = new Float32Array(CONTEXT * characters.length);
    [...context].forEach((character, position) => {
        values[position * characters.length + characters.indexOf(character)] = 1;
    });
    return values;
}

// A sample is the CONTEXT characters before a place in the text, [CONTEXT, characters], and
// the answer is the character at that place, one-hot.
const dataset = new gw.data.Dataset(async (end) => ({
    "x": new gw.data.Tensor(encode(TEXT.slice(end - CONTEXT, end)), [CONTEXT, characters.length]),
    "y": new gw.data.Tensor(characters.map((character) => (character === TEXT[end] ? 1 : 0)), [characters.length])
}), { "batch": 32, "shuffle": true });
for (let end = CONTEXT; end < TEXT.length; end++) {
    dataset.add(end);
}

// --- The loss for classes -------------------------------------------------------------------

// Softmax cross-entropy: -log(the probability the network gives the right character), written
// so that it never takes the log of 0. See classification/spirals/main.mjs for how it works.
class SoftmaxCrossEntropy extends gw.losses.Loss {
    call(yTrue, yPred, ops) {
        const trueScore = ops.reduceSum(ops.mul(yTrue, yPred), [1], true);
        return ops.log(ops.reduceSum(ops.exp(ops.sub(yPred, trueScore)), [1]));
    }
}

// --- The network ----------------------------------------------------------------------------

// One score per character. The first Dense layer has weights for every character at every
// place of the context, so it learns which letters go together where.
const input = new gw.layers.Input({ "shape": [CONTEXT, characters.length] });
const flat = new gw.layers.Flatten().connect(input);
const hidden = new gw.layers.Dense({ "units": 96, "activation": "relu" }).connect(flat);
const scores = new gw.layers.Dense({ "units": characters.length }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new SoftmaxCrossEntropy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.005 })
});

// --- Writing --------------------------------------------------------------------------------

// Writes `length` characters after `start`. Softmax turns the scores into probabilities, and
// the next character is drawn with them. The temperature divides the scores first: below 1,
// likely characters become likelier (safer text that repeats itself); above 1, unlikely ones
// do (more surprising text, with more mistakes).
async function write(start, length, temperature) {
    let text = start;
    for (let i = 0; i < length; i++) {
        using batch = new gw.data.Tensor(encode(text.slice(-CONTEXT)), [1, CONTEXT, characters.length]);
        using output = await model.predict(batch);
        const weights = Array.from(await output.data(), (score) => score / temperature);
        const largest = Math.max(...weights);
        const chances = weights.map((weight) => Math.exp(weight - largest));
        // Draws a character: a random point on a line made of the chances, end to end.
        let point = random() * chances.reduce((a, b) => a + b, 0);
        let next = 0;
        while (next < chances.length - 1 && point >= chances[next]) {
            point -= chances[next];
            next++;
        }
        text += characters[next];
    }
    return text;
}

// --- Train, and watch it learn to write -----------------------------------------------------

// fit() waits for the callback, so it can write a few words with the network as it is.
await model.fit(dataset, {
    "epochs": 40,
    "callbacks": {
        "onEpochEnd": async (epoch, logs) => {
            if ([0, 4, 14, 39].includes(epoch)) {
                console.log(`\nepoch ${epoch + 1}, loss ${logs.losses.train[0].toFixed(3)}:`);
                console.log(`  ${await write("the weaver", 70, 0.5)}`);
            }
        }
    }
});

console.log("\nTemperature 0.3, safe:");
console.log(`  ${await write("the children", 150, 0.3)}`);
console.log("Temperature 1, surprising:");
console.log(`  ${await write("the children", 150, 1)}`);

await model.dispose();
