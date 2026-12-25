// What a kernel declares of the dtypes it takes (the `dtypes` of registerKernel() in kernels.js),
// and how a node's dtype meets it (see "Kernel registry" and "Three dtypes per computation" in
// docs/plans/2026-11-27-core-architecture.md). An entry names three roles: the dtype tensors are
// stored in (the node's result, and its inputs of the same dtype), the one the kernel calculates
// in, and the one it sums in. A kernel takes a node whose result is stored in a dtype it declares,
// and also a narrower float whose values are held in a dtype it declares: the compiler casts
// around it. The kernel is made for the node as if it were of that dtype, which its values already
// are where they are held, and its result is rounded to the node's dtype afterwards:
// - On a device whose memory is host memory: a packed float that the host holds in a wider array
//   of its own (bfloat16, the FP8 and FP4 formats and codebooks in float32; wider packed floats in
//   float64), rounded as the host rounds the result of every kernel of a packed dtype (hostStep()
//   in core/runtime/executable/units.js). That is what the reference does too, so the result is
//   the same, bit for bit.
// - On a device with memory of its own (a GPU): a float that the device stores in float32
//   (`device.storageDType()`: bfloat16, and float16 and FP8 where it has no 16-bit storage), for a
//   kernel of float32; the kernel writes memory of its own, which the backend's kernel of `cast`
//   rounds into the result (castAround() in core/runtime/executable/units.js).
// A composite op, whose reference rounds every value its decomposition stores, is never cast
// around.

import { getDType } from "../core/dtype/index.js";
import { getOp } from "../ops/registry.js";

// The dtype of each host array that a packed dtype is held in.
const ARRAY_DTYPES = new Map([[Float32Array, "float32"], [Float64Array, "float64"]]);

/**
 * The dtype the host calculates a dtype in: the dtype itself if it is native; for a packed dtype
 * its host array's, float32 (small floats, codebooks) or float64 (integers, which then cannot
 * wrap before they saturate, and wide floats).
 */
export function hostDType(dtype) {
    const resolved = getDType(dtype);
    return resolved.packed ? ARRAY_DTYPES.get(resolved.array) : resolved.name;
}

/**
 * A dtype entry of a kernel, { storage, compute, accumulate } as dtype names: from a dtype (by
 * name or gw.dtypes object), which the kernel stores and calculates in, or from an entry whose
 * compute dtype defaults to its storage dtype, and whose accumulation dtype to its compute dtype.
 */
export function dtypeEntry(entry) {
    if (typeof entry === "string" || !Object.hasOwn(entry, "storage")) {
        const name = getDType(entry).name;
        return { "storage": name, "compute": name, "accumulate": name };
    }
    const storage = getDType(entry.storage).name;
    const compute = getDType(entry.compute ?? storage).name;
    return { storage, compute, "accumulate": getDType(entry.accumulate ?? compute).name };
}

// The dtype a kernel of `op` may be cast around in for a node of `dtype` on `device` (see above),
// or null.
function castDType(op, dtype, device) {
    const resolved = getDType(dtype);
    if (resolved.kind !== "float" || getOp(op).decompose) {
        return null;
    }
    if (device.hostMemory === false) {
        return resolved.name !== "float32" && device.storageDType?.(resolved.name) === "float32" ? "float32" : null;
    }
    return resolved.packed ? ARRAY_DTYPES.get(resolved.array) : null;
}

/**
 * How a kernel takes a node whose result is of `dtype`, on `device`: its entry ({ storage,
 * compute, accumulate }, the storage being `dtype`), with `as`, the dtype it is made for: `dtype`
 * itself, or the dtype it is cast around in. Null if it takes neither. A kernel that declares no
 * dtypes takes every one, calculated in the host's dtype for it (hostDType()).
 */
export function kernelTakes(kernel, dtype, device) {
    const name = getDType(dtype).name;
    if (kernel.dtypes === null) {
        const compute = hostDType(name);
        return { "storage": name, compute, "accumulate": compute, "as": name };
    }
    const own = kernel.dtypes(name);
    if (own !== null) {
        return { ...own, "as": name };
    }
    const wide = castDType(kernel.op, name, device);
    const entry = wide === null ? null : kernel.dtypes(wide);
    return entry === null ? null : { ...entry, "storage": name, "as": wide };
}

/**
 * A node as a kernel that takes it `as` another dtype sees it (kernelTakes()): its result, and its
 * inputs of the result's dtype, in that dtype, with the node's own dtype as `stored` (for a kernel
 * whose arithmetic depends on it). The node itself where `as` is its dtype.
 */
export function nodeAs(node, as) {
    const { dtype } = node.output;
    if (as === dtype) {
        return node;
    }
    return {
        ...node,
        "inputs": node.inputs.map((input) => (input.dtype === dtype ? { ...input, "dtype": as } : input)),
        "output": { ...node.output, "dtype": as },
        "stored": dtype
    };
}
