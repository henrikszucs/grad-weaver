// Test data and helpers for models that several test files share. Written with the public package
// only, and free of node: imports, so that the GPU cases (webgpu-cases/), which also run in a
// browser, can use them too.

import gw from "../src/index.js";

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
