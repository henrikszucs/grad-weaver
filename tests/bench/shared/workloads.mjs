// The benchmarks that train.mjs (GradWeaver alone) and compare.mjs (GradWeaver against PyTorch,
// TensorFlow and TensorFlow.js) run: fixed models on real datasets, each described as data, so
// that every framework builds the same model, and the samples they train and test on.

import { load } from "../../../datasets/index.mjs";

// The steps at the start that are not timed: the first steps compile kernels and plan memory.
export const WARMUP = 10;
// Test samples a model is measured on afterwards (windows of text for a Transformer).
export const TEST_SAMPLES = 2000;
export const TEST_WINDOWS = 100;

/**
 * Each benchmark: its dataset, the sizes of the hidden Dense layers, and the batch size. A
 * convolutional network also has "filters": before the Dense layers, a 3 x 3 convolution layer
 * ("same" padding, relu) with that many filters for each number, each followed by 2 x 2 max
 * pooling. Those two are the networks of the mnist and cifar10 tutorials in examples/image/,
 * without the batch normalization and dropout that the cifar10 tutorial adds: the benchmarks stay
 * as they were, so that timings can be compared over time. Images are classified (accuracy); the
 * housing prices are a regression (mean absolute error). Their optimizer is Adam with a learning
 * rate of 0.001; Dense and convolution kernels start He-normal, biases at zero.
 *
 * "shakespeare" is the Transformer of the nlp/shakespeare tutorial: windows of characters, an
 * Embedding and a PositionEmbedding of `width`, `blocks` blocks of causal MultiHeadAttention
 * (`heads` heads of width / heads) and two Dense layers (4 x width with GELU's tanh form, then
 * width), each part with LayerNormalization before it and a residual connection, then
 * LayerNormalization and a score for every character, a loss at every position, and AdamW with a
 * learning rate of 0.003 (no warm-up). Accuracy is of the next character at every position.
 */
export const BENCHMARKS = {
    "mnist": { "dataset": "mnist", "hidden": [128], "batch": 128 },
    "mnist-cnn": { "dataset": "mnist", "filters": [32, 64], "hidden": [64], "batch": 128 },
    "fashion-mnist": { "dataset": "fashion-mnist", "hidden": [128], "batch": 128 },
    "cifar10": { "dataset": "cifar10", "hidden": [512, 256], "batch": 128 },
    "cifar10-cnn": { "dataset": "cifar10", "filters": [32, 64, 64], "hidden": [64], "batch": 128 },
    "cifar100": { "dataset": "cifar100", "hidden": [512, 256], "batch": 128 },
    "california-housing": { "dataset": "california-housing", "hidden": [64, 64], "batch": 64 },
    "shakespeare": { "dataset": "tiny-shakespeare", "transformer": { "context": 64, "width": 64, "heads": 4, "blocks": 2 }, "batch": 64 }
};

// Random numbers from a seed (mulberry32), so that every run picks the same windows of text.
export function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/**
 * The samples of a benchmark: { shape, outputs, kind, train, test }. `shape` is the shape the
 * model takes a sample in, and `outputs` its number of scores (classes, characters) or values.
 * kind: "classes" (y one-hot), "regression" (y the values) or "tokens" (x and y int32 class
 * numbers, y the next character at every position). train(count) gives that many training
 * samples, test is the test samples; each { x, y }, typed arrays.
 */
export async function samplesOf(benchmark) {
    const data = await load(benchmark.dataset, { "download": false });
    if (benchmark.transformer) {
        return windowsOf(data.text, benchmark.transformer.context);
    }
    if (data.train) {
        const size = data.shape.reduce((a, b) => a * b, 1);
        // A network of Dense layers takes all the values of an image in one row. A convolutional
        // network takes [height, width, channels], where a grey image has one channel.
        let shape = [size];
        if (benchmark.filters) {
            shape = data.shape.length === 2 ? [...data.shape, 1] : data.shape;
        }
        const classes = data.classes.length;
        const sample = (part, index) => {
            const x = new Float32Array(size);
            for (let i = 0; i < size; i++) {
                x[i] = part.images[index * size + i] / data.maxValue;
            }
            const y = new Float32Array(classes);
            y[part.labels[index]] = 1;
            return { x, y };
        };
        return {
            shape,
            "outputs": classes,
            "kind": "classes",
            "train": (count) => Array.from({ "length": count }, (_, index) => sample(data.train, index % data.train.count)),
            "test": Array.from({ "length": Math.min(TEST_SAMPLES, data.test.count) }, (_, index) => sample(data.test, index))
        };
    }
    // California Housing: 8 features, scaled to a mean of 0 and a standard deviation of 1, and the
    // median house value in units of $100,000. Every fifth district is a test district.
    const columns = data.columns.slice(0, -1);
    const target = data.columns.at(-1);
    const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
    const trainRows = data.rows.filter((_, index) => index % 5 !== 0);
    const testRows = data.rows.filter((_, index) => index % 5 === 0);
    const means = columns.map((column) => mean(trainRows.map((row) => row[column])));
    const deviations = columns.map((column, index) => Math.sqrt(mean(trainRows.map((row) => (row[column] - means[index]) ** 2))));
    const sample = (row) => ({
        "x": Float32Array.from(columns, (column, index) => (row[column] - means[index]) / deviations[index]),
        "y": Float32Array.of(row[target] / 100000)
    });
    return {
        "shape": [columns.length],
        "outputs": 1,
        "kind": "regression",
        "train": (count) => Array.from({ "length": count }, (_, index) => sample(trainRows[index % trainRows.length])),
        "test": testRows.slice(0, TEST_SAMPLES).map(sample)
    };
}

// Windows of `context` characters of the plays as class numbers, and the window moved on by one:
// training windows from the first 90% of the text, test windows from the rest.
function windowsOf(text, context) {
    const characters = [...new Set(text)].sort();
    const numberOf = new Map(characters.map((character, index) => [character, index]));
    const encoded = Int32Array.from(text, (character) => numberOf.get(character));
    const split = Math.floor(text.length * 0.9);
    const window = (start) => ({ "x": encoded.slice(start, start + context), "y": encoded.slice(start + 1, start + context + 1) });
    const testRandom = randomNumbers(8);
    return {
        "shape": [context],
        "outputs": characters.length,
        "kind": "tokens",
        // The same windows on every call, so that every framework trains on them.
        "train": (count) => {
            const random = randomNumbers(7);
            return Array.from({ "length": count }, () => window(Math.floor(random() * (split - context - 1))));
        },
        "test": Array.from({ "length": TEST_WINDOWS }, () => window(split + Math.floor(testRandom() * (text.length - split - context - 1))))
    };
}

// How a benchmark's result reads: accuracy, or the mean absolute error in dollars.
export function describeResult(result) {
    return result.accuracy !== undefined
        ? `accuracy ${(result.accuracy * 100).toFixed(1)}%`
        : `error $${Math.round(result.meanAbsoluteError).toLocaleString("en")}`;
}

/**
 * The result of a model's answers (scores, or values, of every test sample, one after the
 * other) on the test samples: { accuracy } (of the highest score, at every position of a
 * window), or { meanAbsoluteError } in dollars for the housing prices.
 */
export function resultOf(samples, answers) {
    const { outputs, test, kind } = samples;
    if (kind === "regression") {
        const error = test.reduce((sum, { y }, index) => sum + Math.abs(answers[index] - y[0]), 0) / test.length;
        return { "meanAbsoluteError": error * 100000 };
    }
    // The true class of each row of scores: from a one-hot row, or a class number.
    const truths = kind === "tokens" ? test.flatMap(({ y }) => Array.from(y)) : test.map(({ y }) => y.indexOf(1));
    let right = 0;
    truths.forEach((truth, row) => {
        let best = 0;
        for (let k = 1; k < outputs; k++) {
            if (answers[row * outputs + k] > answers[row * outputs + best]) {
                best = k;
            }
        }
        right += best === truth ? 1 : 0;
    });
    return { "accuracy": right / truths.length };
}
