// Sentiment analysis: is a short review positive or negative? Shows how text becomes numbers
// (words, a vocabulary, a "bag of words" with word pairs), a loss and a metric for two classes
// (binary cross-entropy and accuracy), and what the network has learned about each word.
//
// Run it:  npm run build && node examples/nlp/sentiment/main.mjs
//
// The reviews are made up here from a few patterns, from a seed, so the tutorial needs no
// files. Real reviews would come from a file or a database, with labels given by people.

import gw from "gradweaver";

// --- The data -------------------------------------------------------------------------------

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
const random = randomNumbers(4);
const pick = (items) => items[Math.floor(random() * items.length)];

const THINGS = ["food", "service", "staff", "pizza", "coffee", "room", "music", "view", "dessert", "waiter", "menu", "location"];
const GOOD = ["good", "great", "excellent", "lovely", "amazing", "perfect", "wonderful", "nice"];
const BAD = ["bad", "awful", "terrible", "poor", "horrible", "disappointing", "mediocre", "dreadful"];
const STRONG = ["really", "very", "so", "quite", "absolutely"];

// One review, and whether it is positive. Several patterns put "not" before a word, which then
// means the opposite.
function makeReview() {
    const positive = random() < 0.5;
    const thing = pick(THINGS);
    switch (Math.floor(random() * 5)) {
        case 0:
            return { "text": `the ${thing} was ${random() < 0.5 ? `${pick(STRONG)} ` : ""}${pick(positive ? GOOD : BAD)}`, positive };
        case 1:
            return { "text": `the ${thing} was not ${pick(positive ? BAD : GOOD)}`, positive };
        case 2:
            return { "text": `i ${pick(positive ? ["loved", "liked", "enjoyed"] : ["hated", "disliked"])} the ${thing}`, positive };
        case 3:
            return { "text": positive ? `i could not fault the ${thing}` : `i did not like the ${thing}`, positive };
        default:
            return { "text": `${pick(positive ? GOOD : BAD)} ${thing}, we will ${positive ? "" : "not "}come back`, positive };
    }
}

const training = Array.from({ "length": 1500 }, makeReview);
// New reviews, kept apart to measure the network on.
const test = Array.from({ "length": 300 }, makeReview);

// --- From text to numbers -------------------------------------------------------------------

// The words of a text, in lower case, without punctuation.
const wordsOf = (text) => text.toLowerCase().match(/[a-z]+/g) ?? [];

// What the network sees of a text: its words, and each pair of neighbouring words. A pair
// keeps a little of the order, so that "not good" is something else than "good".
function featuresOf(text) {
    const words = wordsOf(text);
    return [...words, ...words.slice(1).map((word, index) => `${words[index]} ${word}`)];
}

// The vocabulary: every feature that occurs at least twice in the training reviews, each with
// its position in the input. Rarer ones would only teach the network single reviews by heart.
const counts = new Map();
for (const { text } of training) {
    for (const feature of new Set(featuresOf(text))) {
        counts.set(feature, (counts.get(feature) ?? 0) + 1);
    }
}
const vocabulary = new Map([...counts].filter(([, count]) => count >= 2).map(([feature], index) => [feature, index]));
console.log(`${vocabulary.size} words and word pairs in the vocabulary`);

// A "bag of words": one number per entry of the vocabulary, 1 if the text has it and 0 if not.
// Words that are not in the vocabulary are left out.
function encode(text) {
    const values = new Float32Array(vocabulary.size);
    for (const feature of featuresOf(text)) {
        const position = vocabulary.get(feature);
        if (position !== undefined) {
            values[position] = 1;
        }
    }
    return values;
}

// A sample is the bag of words, and the label is 1 for positive and 0 for negative.
function makeDataset(reviews) {
    const dataset = new gw.data.Dataset(async ({ text, positive }) => ({
        "x": new gw.data.Tensor(encode(text), [vocabulary.size]),
        "y": new gw.data.Tensor([positive ? 1 : 0], [1])
    }), { "batch": 32, "shuffle": true });
    dataset.add(...reviews);
    return dataset;
}

// --- A loss and a metric for two classes ----------------------------------------------------

// With two classes, one score is enough: above 0 means positive. The sigmoid function turns it
// into the probability of "positive", and binary cross-entropy is -log(the probability of the
// true answer). Written as relu(s) - s * y + log(1 + exp(-|s|)), which is the same number, no
// exp() can overflow, whatever the score s.
class BinaryCrossEntropy extends gw.losses.Loss {
    call(yTrue, yPred, ops) {
        const loss = ops.add(
            ops.sub(ops.relu(yPred), ops.mul(yPred, yTrue)),
            ops.log(ops.add(ops.exp(ops.neg(ops.abs(yPred))), 1))
        );
        // One value per review: the mean over its one score.
        return ops.reduceMean(loss, [1]);
    }
}

// The share of reviews the network gets right.
class BinaryAccuracy extends gw.metrics.Metric {
    build() {
        this.wrong = this.addVariable("wrong", []);
        this.seen = this.addVariable("seen", []);
    }

    update(yTrue, yPred, ops) {
        // The answer is 1 (positive) for a score above 0. It differs from the label by 1 when
        // it is wrong, and by 0 when it is right.
        const answers = ops.cast(ops.greater(yPred, 0), "float32");
        const wrong = ops.reduceSum(ops.abs(ops.sub(answers, yTrue)));
        ops.assign(this.wrong, ops.add(ops.read(this.wrong), ops.cast(wrong, "float64")));
        ops.assign(this.seen, ops.add(ops.read(this.seen), ops.cast(ops.dim(yPred, 0), "float64")));
    }

    result(ops) {
        return ops.sub(1, ops.div(ops.read(this.wrong), ops.read(this.seen)));
    }
}

// --- The network ----------------------------------------------------------------------------

const input = new gw.layers.Input({ "shape": [vocabulary.size] });
const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu" }).connect(input);
const score = new gw.layers.Dense({ "units": 1 }).connect(hidden);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [score],
    "losses": [new BinaryCrossEntropy()],
    "metrics": [new BinaryAccuracy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
});

// --- Train ----------------------------------------------------------------------------------

await model.fit(makeDataset(training), {
    "epochs": 10,
    "validationData": makeDataset(test),
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            if (epoch % 2 === 1) {
                console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(3)}, accuracy on new reviews ${(logs.metrics.val[0] * 100).toFixed(1)}%`);
            }
        }
    }
});

// --- Use it ---------------------------------------------------------------------------------

// The probability of "positive" for each text, from the scores (the sigmoid function).
async function positiveChance(texts) {
    const values = new Float32Array(texts.length * vocabulary.size);
    texts.forEach((text, index) => values.set(encode(text), index * vocabulary.size));
    using batch = new gw.data.Tensor(values, [texts.length, vocabulary.size]);
    using output = await model.predict(batch);
    return Array.from(await output.data(), (s) => 1 / (1 + Math.exp(-s)));
}

// Reviews the network has not seen. Each pattern was in the training data, but not with these
// words; "friendly" is not in the vocabulary at all, so that review is judged without it.
const reviews = [
    "The dessert was absolutely wonderful!",
    "The music was not bad.",
    "I did not like the location.",
    "I could not fault the menu.",
    "Dreadful coffee, we will not come back.",
    "The waiter was friendly."
];
console.log("\nNew reviews:");
const chances = await positiveChance(reviews);
reviews.forEach((text, index) => {
    const chance = chances[index];
    console.log(`  ${(chance > 0.5 ? `positive ${(chance * 100).toFixed(0)}%` : `negative ${((1 - chance) * 100).toFixed(0)}%`).padEnd(14)} ${text}`);
});

// A few words and pairs on their own, as if each were a whole review: what the network has
// learned about them. Without the pairs, "not great" would be "not" and "great", and the
// network could not tell it from "great".
console.log("\nWords and pairs on their own:");
const probes = ["great", "not great", "awful", "not awful"];
const probeChances = await positiveChance(probes);
probes.forEach((text, index) => {
    const chance = probeChances[index];
    console.log(`  ${(chance > 0.5 ? `positive ${(chance * 100).toFixed(0)}%` : `negative ${((1 - chance) * 100).toFixed(0)}%`).padEnd(14)} "${text}"`);
});

await model.dispose();
