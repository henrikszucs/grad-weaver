// Test data and helpers for models that several test files share. Written with the public package
// only, and free of node: imports, so that the GPU cases (cases/webgpu/), which also run in a
// browser, can use them too.

import gw from "../../src/index.js";

/**
 * Samples of a smooth regression, { x, y } of plain arrays: 8 inputs from sines (times `scale`),
 * 2 outputs from a cosine and a sine.
 */
export function waveSamples(count, scale = 1) {
    return Array.from({ "length": count }, (_, i) => ({
        "x": Array.from({ "length": 8 }, (__, k) => Math.sin(i * 0.7 + k) * scale),
        "y": [Math.cos(i * 0.3), Math.sin(i * 0.2)]
    }));
}

// A dataset of { x, y } samples of plain arrays, each a tensor of its length. `options` go to the
// Dataset ({ batch, ... }).
export function arrayDataset(samples, options = {}) {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [x.length]), "y": new gw.data.Tensor(y, [y.length]) }), options);
    dataset.add(...samples);
    return dataset;
}

/**
 * Samples of three classes, { x, y }: 16 features from `uniform()` (a Random's), the class that
 * of three sums of them is the largest, as y: one-hot, or with `numbers` the class's number alone.
 */
export function classSamples(count, uniform, numbers = false) {
    return Array.from({ "length": count }, () => {
        const x = Array.from({ "length": 16 }, () => uniform());
        const sums = [x[0] + x[1], x[2] + x[3], x[4] + x[5]];
        const label = sums.indexOf(Math.max(...sums));
        return { x, "y": numbers ? [label] : [0, 1, 2].map((index) => (index === label ? 1 : 0)) };
    });
}

// A target tensor of classSamples(): a one-hot row, or a class number as int32.
export const classTarget = (y) => (y.length === 1 ? new gw.data.Tensor(y, [], { "dtype": "int32" }) : new gw.data.Tensor(y, [y.length]));

// The classification and segmentation losses, for the GPU cases that train with each:
// [make, numbers, activation], whether the loss takes class numbers (else one-hot rows), and the
// activation of the output of 3 that it takes (Dice and Tversky take probabilities).
export const CLASSIFICATION_LOSSES = [
    [() => new gw.losses.SoftmaxCrossEntropy({ "labelSmoothing": 0.1 })],
    [() => new gw.losses.SparseSoftmaxCrossEntropy({ "labelSmoothing": 0.1 }), true],
    [() => new gw.losses.BinaryCrossEntropy({ "labelSmoothing": 0.1 })],
    [() => new gw.losses.KLDivergence()],
    [() => new gw.losses.BinaryFocalCrossEntropy({ "applyClassBalancing": true })],
    [() => new gw.losses.SoftmaxFocalCrossEntropy({ "gamma": 0.5, "labelSmoothing": 0.1 })],
    [() => new gw.losses.SparseSoftmaxFocalCrossEntropy(), true],
    [() => new gw.losses.Hinge()],
    [() => new gw.losses.SquaredHinge()],
    [() => new gw.losses.CategoricalHinge()],
    [() => new gw.losses.Dice(), false, "sigmoid"],
    [() => new gw.losses.Tversky({ "alpha": 0.3, "beta": 0.7 }), false, "sigmoid"]
];

// The chunks that export() writes, in one Uint8Array. `options` as Model.export()'s; `onChunk`
// sees each chunk and the file it belongs to.
export async function exportBytes(model, options = {}, onChunk = () => {}) {
    const chunks = [];
    await model.export((chunk, file) => {
        onChunk(chunk, file);
        chunks.push(chunk);
    }, options);
    return concatBytes(chunks);
}

// Byte arrays one after the other, in one Uint8Array.
export function concatBytes(chunks) {
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return bytes;
}
