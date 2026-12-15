// Reductions with few results of long sums on WebGL (reduceSum, reduceMean, reduceMax), split into
// chunks as on WebGPU (webgpu/shaders/reduce-split.js): a pixel per result would leave most of a
// GPU idle where there are few (a convolution's bias gradient sums every position of a batch of
// images into each of a few channels). A pixel per chunk of a result draws its partial reduction
// into the kernel's own texture, neighbouring pixels taking neighbouring results of one chunk, so
// that they read neighbouring memory; then a pixel per result reduces its chunks. Kernel
// selection takes it where splitPays(), for float32 results.

import { sizeOf } from "../../../core/graph/shape.js";
import { Glsl, inputsOf, maxOf, widen } from "../glsl/index.js";
import { groupLayout, pass, scratchInput } from "./groups.js";
// Elements a pixel of the first draw reduces at most, and the results below which splitting pays.
import { CHUNK, FEW } from "./packing.js";

// Elements a pixel of the first draw reduces: about the square root of a result's, so that the
// first draw's loops and the second's are as long, and at least 32 (normalize-split.js's too).
export const chunkOf = (size) => Math.min(CHUNK, Math.max(32, Math.ceil(Math.sqrt(size))));

// True where the split kernel pays: few results, each of elements for several chunks.
export function reduceSplitPays(node) {
    const results = sizeOf(node.output.shape);
    return results > 0 && results < FEW && sizeOf(node.inputs[0].shape) / results >= 4 * CHUNK;
}

// The two draws (passesKernel()): partial reductions of chunks, then their reductions.
export function reduceSplitPasses(node, target) {
    const [x] = node.inputs;
    const max = node.op === "reduceMax";
    const combine = (glsl, a, b) => (max ? maxOf(glsl, a, b, "float32") : `${a} + ${b}`);
    const partial = new Glsl(target);
    const groups = groupLayout(partial, x.shape, node.attrs.axes);
    const results = groups.groups;
    const chunk = chunkOf(groups.size);
    const chunks = Math.ceil(groups.size / chunk);
    const index = partial.index;
    const read = (element) => widen(partial, `input0_at(base + ${groups.element(element)})`, x.dtype, "float");
    const first = pass(partial, {
        "inputs": [[0, inputsOf(node)[0]]],
        "count": results * chunks,
        "body": [
            `${index} base = ${groups.base(partial.mod("i", results))};`,
            partial.code`${index} start = ${partial.div("i", results)} * ${chunk};`,
            // The largest from the chunk's first element, which every chunk has.
            `float result = ${max ? read("start") : "0.0"};`,
            `${partial.loop("j", chunk)} {`,
            `    ${index} r = start + j;`,
            `    if (r < ${partial.literal(groups.size)}) {`,
            `        result = ${combine(partial, "result", read("r"))};`,
            "    }",
            "}"
        ],
        "value": "result",
        "output": "scratch0"
    });
    const total = new Glsl(target);
    const body = [
        `float result = ${max ? "input0_at(i)" : "0.0"};`,
        `${total.loop("k", chunks)} {`,
        `    result = ${combine(total, "result", total.code`input0_at(k * ${results} + i)`)};`,
        "}"
    ];
    if (node.op === "reduceMean") {
        body.push(`result = result / ${groups.size}.0;`);
    }
    const second = pass(total, { "inputs": [scratchInput(results * chunks)], "count": results, body, "value": "result", "output": "result" });
    return { "passes": [first, second], "scratch": [{ "count": results * chunks }] };
}
