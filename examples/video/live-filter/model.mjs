// The network of the live filter, for main.mjs (Node) and page.mjs (the browser): it learns a
// colour filter from examples, one pixel at a time, and then runs on whole frames.
//
// A pixel's colour comes as three numbers from 0 to 255, what Tensor.fromPixels() gives and
// toPixels() takes, so the network divides by 255 first and multiplies by 255 last.

import gw from "gradweaver";

// --- The filter to learn --------------------------------------------------------------------

// A film look: warm tones (sepia), a gentle S-curve of contrast, and blacks lifted to grey. It
// is written by hand here; the network only sees colours before and after.
/** @param {number[]} colour red, green and blue, 0 to 255 */
export function filmLook(colour) {
    const [red, green, blue] = colour;
    const warm = [
        0.393 * red + 0.769 * green + 0.189 * blue,
        0.349 * red + 0.686 * green + 0.168 * blue,
        0.272 * red + 0.534 * green + 0.131 * blue
    ];
    return warm.map((value) => {
        const x = Math.min(value, 255) / 255;
        return 20 + 225 * x * x * (3 - 2 * x);
    });
}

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

// --- The network ----------------------------------------------------------------------------

// Multiplies by a fixed number: a layer without weights, made with the op builder.
class Scale extends gw.layers.Layer {
    constructor(options) {
        super(options);
        this.factor = options.factor;
    }

    call([x], ops) {
        return ops.mul(x, this.factor);
    }
}

// The network for inputs of `shape`, the last axis a pixel's three colours: [3] for pixels one
// by one, [height, width, 3] for frames. A Dense layer works on the last axis, so the same
// weights fit both; they are named, so that one network's weights load into the other.
export function filterNetwork(shape, resources) {
    const input = new gw.layers.Input({ shape });
    const scaled = new Scale({ "factor": 1 / 255 }).connect(input);
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu" }).connect(scaled);
    const colours = new gw.layers.Dense({ "name": "colours", "units": 3, "activation": "sigmoid" }).connect(hidden);
    const output = new Scale({ "factor": 255 }).connect(colours);
    return gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.MeanAbsoluteError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
        resources
    });
}

/**
 * Trains the network on random colours and what the film look makes of them, and resolves to
 * { bytes, error }: its weights, saved, and how far its colours are from the filter's, in levels
 * of 255. `log(epoch, error)` follows the training.
 * @param {{ resources?: string[], epochs?: number, log?: (epoch: number, error: number) => void }} [options]
 */
export async function trainFilter({ resources, epochs = 30, log = () => {} } = {}) {
    const random = randomNumbers(7);
    const dataset = new gw.data.Dataset(async (colour) => ({
        "x": new gw.data.Tensor(colour, [3]),
        "y": new gw.data.Tensor(filmLook(colour), [3])
    }), { "batch": 64, "shuffle": true });
    dataset.add(...Array.from({ "length": 2000 }, () => [random() * 255, random() * 255, random() * 255].map(Math.round)));
    const validation = dataset.split(0.2);
    const network = await filterNetwork([3], resources);
    await network.fit(dataset, {
        epochs,
        "callbacks": { "onEpochEnd": (epoch, logs) => log(epoch, logs.metrics.train[0]) }
    });
    const { metrics } = await network.evaluate(validation);
    const chunks = [];
    await network.export((chunk) => {
        chunks.push(chunk);
    });
    await network.dispose();
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    chunks.reduce((offset, chunk) => {
        bytes.set(chunk, offset);
        return offset + chunk.length;
    }, 0);
    return { bytes, "error": metrics[0] };
}

// The network for frames of `width` by `height`, with the weights `bytes` of trainFilter().
export async function frameFilter(width, height, bytes, resources) {
    const network = await filterNetwork([height, width, 3], resources);
    await network.importWeights(bytes);
    return network;
}
