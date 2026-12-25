// "wasm" kernels of attention and attentionGrad (ops/definitions/composite/attention.js and
// attention-grad.js), and of attentionDropout and attentionDropoutGrad (attention-dropout.js), for
// float32 and float64: a head of a sample at a time (attention-heads.js),
// its products in WebAssembly and its softmax in JavaScript, bit for bit the "js" kernels'. Each
// is a job whose units, the heads of the samples, the device's threads share; each thread has
// scratch memory of its own, which the kernel asks the plan for.

import "../../../ops/definitions/index.js";
import { gradientSizes } from "../../../ops/definitions/composite/attention.js";
import { maskStrides } from "../../cpu/attention-softmax.js";
import { defineJob } from "../../cpu/threads/jobs.js";
import { runJob } from "../../cpu/threads/run.js";
import { heads, scratchParts } from "./attention-heads.js";
import { productModuleText } from "./product-text.js";
import { moduleKey, registerWasmKernel, sameDType, SIZES } from "./register.js";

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

// A kernel of attention (`gradient` false) or attentionGrad; with `dropout`, of attentionDropout
// or attentionDropoutGrad, whose fifth input is the step.
function create(node, device, gradient, dropout) {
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
    const instances = moduleKey(device, productModuleText, { dtype, "contiguous": true, "epilogue": null });
    const job = {
        "key": instances,
        dtype, batch, steps, positions, "heads": count, keyDim, valueDim, "causal": node.attrs.causal,
        "maskStrides": maskStrides(mask), "sampleSizes": gradientSizes(query, key, value),
        offsets, scratchBytes, "q": 0, "k": 0, "v": 0, "mask": 0, "o": 0, "g": 0, "out": 0, "scratch": 0, "memoryBytes": 0, "dropout": null
    };
    const { rate, seed, stream } = node.attrs;
    return {
        "scratch": device.slots * scratchBytes,
        "run": (inputs, output, scratch) => {
            const sequences = dropout ? [...inputs.slice(0, 4), ...inputs.slice(5)] : inputs;
            job.key = device.keyFor(instances, output.data);
            [job.q, job.k, job.v, job.mask, job.o, job.g] = sequences.map((input) => input.data.byteOffset);
            job.dropout = dropout ? { rate, seed, stream, "counter": inputs[4].data[0] } : null;
            job.out = output.data.byteOffset;
            // No scratch memory where the kernel asked for none (an empty batch).
            job.scratch = scratch?.byteOffset ?? 0;
            // What the operands' memory holds now, which every thread's view of it must cover.
            job.memoryBytes = device.bytesAround(output.data);
            return runJob(device, gradient ? "wasm.attentionGrad" : "wasm.attention", job, output.data);
        }
    };
}

// float32 or float64 sequences (and result and gradient) of the result's dtype; the mask is bools,
// the step of dropout uint32.
const supports = (dropout) => (node) => sameDType(node, dropout ? { "3": "bool", "4": "uint32" } : { "3": "bool" });

for (const [op, gradient, dropout] of [["attention", false, false], ["attentionGrad", true, false], ["attentionDropout", false, true], ["attentionDropoutGrad", true, true]]) {
    registerWasmKernel(op, "heads", { "supports": supports(dropout), "create": (node, device) => create(node, device, gradient, dropout) });
}
