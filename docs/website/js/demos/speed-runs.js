// What the speed demo measures with every library alike: the models (those of the repository's
// benchmarks, tests/bench/shared/workloads.mjs, by the same names), their samples and starting weights
// made from a seed, so that each library gets the same, and how a call is timed.

export const MODELS = {
    "mnist": { "title": "Dense: 784 → 128 → 10 (MNIST's size)", "shape": [784], "hidden": [128], "outputs": 10 },
    "cifar10": { "title": "Dense: 3,072 → 512 → 256 → 10 (CIFAR-10's size)", "shape": [3072], "hidden": [512, 256], "outputs": 10 },
    "mnist-cnn": { "title": "Convolutional: 28 × 28 × 1, 32 and 64 filters (MNIST's size)", "shape": [28, 28, 1], "filters": [32, 64], "hidden": [64], "outputs": 10 },
    "cifar10-cnn": { "title": "Convolutional: 32 × 32 × 3, 32, 64 and 64 filters (CIFAR-10's size)", "shape": [32, 32, 3], "filters": [32, 64, 64], "hidden": [64], "outputs": 10 }
};

/** The values of one sample of a model. */
export const sizeOf = (model) => model.shape.reduce((a, b) => a * b, 1);

// Random numbers from a seed (mulberry32, as the benchmarks'), from 0 to 1.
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

/**
 * `count` samples of a model: { x, y }, x their values from 0 to 1 one after the other, y a
 * one-hot row of a random class each. Random pictures train as fast as real ones.
 */
export function samplesOf(model, count, seed = 1) {
    const random = randomNumbers(seed);
    const x = Float32Array.from({ "length": count * sizeOf(model) }, random);
    const y = new Float32Array(count * model.outputs);
    for (let index = 0; index < count; index++) {
        y[index * model.outputs + Math.floor(random() * model.outputs)] = 1;
    }
    return { x, y };
}

/**
 * The starting weights of a model, as the benchmarks start: kernels He-normal, biases zero. A
 * kernel and a bias per layer, in the order of the layers ({ shape, values }), in GradWeaver's
 * and TensorFlow.js's layouts (a convolution's kernel [height, width, in, out], a Dense one's
 * [in, out]).
 */
export function startingWeights(model, seed = 2) {
    const random = randomNumbers(seed);
    const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    const weights = [];
    const layer = (kernelShape, fanIn) => {
        const deviation = Math.sqrt(2 / fanIn);
        const size = kernelShape.reduce((a, b) => a * b, 1);
        weights.push({ "shape": kernelShape, "values": Float32Array.from({ "length": size }, () => normal() * deviation) });
        weights.push({ "shape": [kernelShape.at(-1)], "values": new Float32Array(kernelShape.at(-1)) });
    };
    let [height, width, channels] = model.shape.length === 3 ? model.shape : [1, 1, model.shape[0]];
    for (const filters of model.filters ?? []) {
        layer([3, 3, channels, filters], 9 * channels);
        [height, width, channels] = [Math.floor(height / 2), Math.floor(width / 2), filters];
    }
    let features = height * width * channels;
    for (const units of [...model.hidden, model.outputs]) {
        layer([features, units], features);
        features = units;
    }
    return weights;
}

/** The median of some numbers. */
export function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/** The largest difference between two lists of scores, relative to the largest score. */
export function largestDifference(scores, reference) {
    let difference = 0;
    let scale = 0;
    for (let index = 0; index < reference.length; index++) {
        difference = Math.max(difference, Math.abs(scores[index] - reference[index]));
        scale = Math.max(scale, Math.abs(reference[index]));
    }
    return Number.isNaN(scores[0]) ? Infinity : difference / Math.max(scale, 1e-30);
}

const now = () => performance.now();

/**
 * The milliseconds of one `call` (async), as the benchmarks time: calls that are not timed first
 * (the first ones compile kernels and plan memory), then passes of several calls, of about
 * `target` milliseconds each, until two in a row agree within 10%, not timed either, then the
 * median of `runs` passes. A call slower than a pass is timed once more after its warm-up.
 * Throws an AbortError when `signal` is aborted, between calls.
 */
export async function timed(call, signal, { warmup = 3, target = 300, runs = 5 } = {}) {
    const step = async () => {
        signal.throwIfAborted();
        const start = now();
        await call();
        return now() - start;
    };
    for (let index = 0; index < warmup; index++) {
        // A slow call needs one call of warm-up, not more.
        if (await step() > 2 * target) {
            break;
        }
    }
    const probe = await step();
    if (probe >= target) {
        return Math.min(probe, await step());
    }
    const calls = Math.min(100, Math.max(1, Math.ceil(target / Math.max(probe, 0.01))));
    const pass = async () => {
        let total = 0;
        for (let index = 0; index < calls; index++) {
            total += await step();
        }
        return total / calls;
    };
    for (let count = 0, last = await pass(); count < 5; count++) {
        const next = await pass();
        if (Math.abs(next - last) <= 0.1 * last) {
            break;
        }
        last = next;
    }
    const times = [];
    for (let run = 0; run < runs; run++) {
        times.push(await pass());
    }
    return median(times);
}
