// WebGL cases: attention and its gradient, kernels of their own on "webgl2" (shaders/attention.js
// and attention-grad.js) and their decompositions on "webgl", against the interpreter, with
// masks, the causal mask, steps that see nothing, sizes that are not multiples of 4, and a device
// that draws one output at a time, which takes a row of the value in several chunks.

import { Random } from "../../../src/core/random.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { attentionGraph, caseList, check, compare, kernelsOf } from "../webgpu/checks.js";

export const { cases, add } = caseList();

// The kernels of attention and attentionGrad on "webgl2"; "webgl" has none, and lowers both.
const KERNELS = ["webgl2.attention.rows", "webgl2.attentionGrad.rows"];

add("attention and its gradient: masks, the causal mask, steps that see nothing, sizes that are not multiples of 4", async ({ device, single, backend }) => {
    const random = new Random(43, "webgl attention");
    // More positions than steps and fewer under the causal mask; a mask per position that hides
    // everything from the second sample; a mask per step and position with the causal mask, which
    // leaves some steps nothing; a mask per head; heads of 16 and 32 numbers, as fusesWell() takes.
    const { graph, fetches, feeds } = attentionGraph(random, [
        [[20, 20, 2, 16, 16], null, true],
        [[5, 7, 3, 6, 5], [BATCH, 1, 1, 7], false],
        [[9, 9, 2, 3, 2], [BATCH, 1, 9, 9], true],
        [[4, 6, 3, 4, 4], [BATCH, 3, 4, 6], false],
        [[4, 21, 1, 8, 8], null, true],
        [[21, 5, 1, 8, 8], [BATCH, 1, 1, 5], true],
        [[6, 6, 2, 32, 24], [BATCH, 1, 1, 6], false]
    ]);
    for (const each of [device, single]) {
        await compare(each, graph, { fetches }, feeds, { "tolerance": 1e-4, backend });
    }
    const kernels = new Set(kernelsOf(device, graph, { fetches }, 2, {}, backend).nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel));
    if (backend === "webgl2") {
        check(KERNELS.every((kernel) => kernels.has(kernel)), `the kernels: ${[...kernels].join(", ")}`);
    } else {
        check(kernels.size === 0, `lowered: ${[...kernels].join(", ")}`);
    }
});
