// "wasm" kernels of attention and attentionGrad (ops/definitions/composite/attention.js and
// attention-grad.js), for float32 and float64: a head of a sample at a time (attention-heads.js),
// its products in WebAssembly and its softmax in JavaScript, bit for bit the "js" kernels'. Each
// is a job whose units, the heads of the samples, the device's threads share; each thread has
// scratch memory of its own, which the kernel asks the plan for.

import "../../../ops/definitions/index.js";
import { gradientSizes } from "../../../ops/definitions/composite/attention-grad.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { defineJob } from "../../js/threads/jobs.js";
import { runJob } from "../../js/threads/run.js";
import { registerKernel } from "../../kernels.js";
import { compileModule } from "../assembler/index.js";
import { heads, scratchParts } from "./attention-heads.js";
import { productModuleText } from "./product-text.js";

const DTYPES = ["float32", "float64"];
const SIZES = { "float32": 4, "float64": 8 };

// The multiply-adds of a head's products: steps x positions scores of keyDim terms, and as many
// weights times values of valueDim terms; the gradient has about three times as many.
const workOf = ({ batch, heads: count, steps, positions, keyDim, valueDim }) => batch * count * steps * positions * (keyDim + valueDim);

for (const [kind, gradient] of [["wasm.attention", false], ["wasm.attentionGrad", true]]) {
    defineJob(kind, {
        "units": (job) => job.batch * job.heads,
        "work": (job) => (gradient ? 3 : 1) * workOf(job),
        "run": (job, start, end, thread) => heads(job, start, end, thread, gradient)
    });
}

// The mask's strides along the scores [batch, heads, steps, positions], to which it broadcasts: 0
// along an axis it has not, or has once.
function maskStrides(shape) {
    const strides = stridesOf(shape);
    const lead = 4 - shape.length;
    return [0, 1, 2, 3].map((axis) => (axis < lead || shape[axis - lead] === 1 ? 0 : strides[axis - lead]));
}

// A kernel of attention (`gradient` false) or attentionGrad.
function create(node, device, gradient) {
    const { dtype } = node.output;
    const size = SIZES[dtype];
    const [query, key, value, mask] = node.inputs.map((input) => input.shape);
    const [batch, steps, count, keyDim] = query;
    const [, positions, , valueDim] = value;
    const sizes = { steps, positions, keyDim, valueDim };
    // Each thread's scratch memory, its parts on 16 bytes.
    const offsets = {};
    let scratchBytes = 0;
    for (const [name, elements] of scratchParts(sizes, gradient)) {
        offsets[name] = scratchBytes;
        scratchBytes += Math.ceil((elements * size) / 16) * 16;
    }
    const job = {
        "key": device.instanceKey(compileModule(productModuleText({ dtype, "contiguous": true, "epilogue": null, "shared": device.shared }))),
        dtype, batch, steps, positions, "heads": count, keyDim, valueDim, "causal": node.attrs.causal,
        "maskStrides": maskStrides(mask), "sampleSizes": gradientSizes(query, key, value),
        offsets, scratchBytes, "q": 0, "k": 0, "v": 0, "mask": 0, "o": 0, "g": 0, "out": 0, "scratch": 0, "memoryBytes": 0
    };
    return {
        "scratch": device.threads * scratchBytes,
        "run": (inputs, output, scratch) => {
            [job.q, job.k, job.v, job.mask, job.o, job.g] = inputs.map((input) => input.data.byteOffset);
            job.out = output.data.byteOffset;
            job.scratch = scratch.byteOffset;
            // What the memory holds now, which every thread's view of it must cover.
            job.memoryBytes = device.memory.buffer.byteLength;
            return runJob(device, gradient ? "wasm.attentionGrad" : "wasm.attention", job, output.data);
        }
    };
}

// float32 or float64 sequences (and result and gradient) of the result's dtype; the mask is bools.
function supports(node) {
    const { dtype } = node.output;
    return DTYPES.includes(dtype) && node.inputs.every((input, index) => (index === 3 ? input.dtype === "bool" : input.dtype === dtype));
}

for (const [op, gradient] of [["attention", false], ["attentionGrad", true]]) {
    registerKernel({
        op, "backend": "wasm", "name": `wasm.${op}.heads`, "dtypes": DTYPES, supports,
        // Cheaper than the "js" kernels (0.25).
        "cost": () => 0.1,
        "create": (node, device) => create(node, device, gradient)
    });
}
