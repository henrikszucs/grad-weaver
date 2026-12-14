// Kernel registry. A kernel is one backend's implementation of one op; an op can have several
// kernels, even on the same backend, and the compiler picks one per node.
// See "Kernel registry" in docs/plans/2026-11-27-core-architecture.md.

import { getOp } from "../ops/registry.js";
import { dtypeEntry, kernelTakes, nodeAs } from "./kernel-dtypes.js";

export { hostDType, kernelTakes, nodeAs } from "./kernel-dtypes.js";

// backend -> op -> [kernel]
const registry = new Map();
const names = new Set();
// backend -> its kernel generator
const generators = new Map();
// backend -> the backend whose kernels and generator it uses too (see inheritKernels())
const inherited = new Map();

/**
 * Lets `backend` use every kernel of `from`, and its kernel generator where it has none of its
 * own: a backend whose memory is host memory ("wasm") runs the "js" kernels on it as they are,
 * and adds kernels of its own where they are faster. The kernels keep their names.
 */
export function inheritKernels(backend, from) {
    inherited.set(backend, from);
}

/**
 * Registers the kernel generator of a backend: what turns a fused group of element-wise
 * instructions into one kernel (see core/compiler/fusion.js).
 * - canGenerate():                  false if this runtime cannot run generated code
 * - canEmit(instruction, program):  true if the generator has code for an instruction
 * - emit(group, values, shapes, device): returns { run(inputs, outputs, constants), source,
 *                                   constants }; constants as a kernel's (registerKernel(), none
 *                                   if left out); run() may return a Promise, as a kernel's may
 * - computeDType(dtype):            optional: the dtype generated code calculates a result of
 *                                   `dtype` in, if not `dtype` itself (for model.plan() and
 *                                   diagnostics)
 */
export function registerGenerator(backend, generator) {
    for (const method of ["canGenerate", "canEmit", "emit"]) {
        if (typeof generator?.[method] !== "function") {
            throw new TypeError(`The kernel generator of backend "${backend}" needs a ${method}() function.`);
        }
    }
    generators.set(backend, { ...generator, backend });
}

// The kernel generator of a backend, or of the backend it inherits from, or null if neither has
// one. Its `backend` is where it was registered, which names its kernels ("js.generated").
export function getGenerator(backend) {
    return generators.get(backend) ?? (inherited.has(backend) ? getGenerator(inherited.get(backend)) : null);
}

/**
 * Registers a kernel.
 * - op, backend: what it implements, and where
 * - name:     unique, e.g. "webgpu.matmul.tiled"
 * - version:  raise when the kernel changes (not read yet: for caches of compiled steps)
 * - dtypes:   the result dtypes it takes: dtypes, or { storage, compute, accumulate } (see
 *             kernel-dtypes.js); or a function from a dtype name to such an entry or null, for
 *             families of dtypes (every packed float, say), whose members are created on first
 *             use. Left out: every dtype, calculated in whatever the dtype's host array is.
 * - requires: device features it needs
 * - supports(node, device): shape and attribute limits. Left out: a *general* kernel, which
 *             accepts everything. Every op a backend offers needs one.
 * - cost(node, device): estimated seconds per call; the lowest wins. Default 1.
 * - create(node, device): returns { run(inputs, output, scratch, constants), scratch,
 *             constants }. `inputs` are { data, shape, dtype }, `output` is the same with `data`
 *             being the buffer to write the result into, `scratch` (bytes, default 0) memory of
 *             the kernel's own, which the plan allocates and hands to every run (a Uint8Array on
 *             a CPU), and `constants` (default none) values the kernel reads, [{ values, dtype }]
 *             (a typed array of the dtype's host values), which the plan writes to the device
 *             once, each to memory of its own, and hands to every run as { data, shape, dtype }.
 *             run() may return another array instead; the caller then copies it. On a CPU
 *             device whose threads are waited for asynchronously (backend/cpu/threads/pool.js),
 *             it may return a Promise of either, which the step waits for. The node's inputs
 *             and output also have `symbolic`, their shape with the batch dimension (BATCH),
 *             and the node has `anyBatch` where its plan is for a batch size other than its
 *             step's first: a kernel may then make code that serves any batch size, and reads
 *             its own's numbers from a constant (backend/webgpu/kernels/batch-sizes.js).
 */
export function registerKernel(definition) {
    const { op, backend, name, version = 1, dtypes, requires = [], supports = null, cost = () => 1, packed = [], create } = definition;
    getOp(op);
    if (typeof backend !== "string" || backend === "") {
        throw new TypeError("A kernel needs a \"backend\".");
    }
    if (typeof name !== "string" || name === "") {
        throw new TypeError("A kernel needs a non-empty name.");
    }
    if (names.has(name)) {
        throw new Error(`Kernel "${name}" is already registered.`);
    }
    if (!Number.isInteger(version) || version < 1) {
        throw new TypeError(`Kernel "${name}": version must be a positive integer.`);
    }
    if (typeof create !== "function") {
        throw new TypeError(`Kernel "${name}" needs a create(node, device) function.`);
    }
    if (typeof cost !== "function" || (supports !== null && typeof supports !== "function")) {
        throw new TypeError(`Kernel "${name}": "cost" and "supports" must be functions.`);
    }
    let entries = null;
    if (typeof dtypes === "function") {
        entries = (dtype) => {
            const entry = dtypes(dtype);
            return entry === null || entry === undefined ? null : dtypeEntry(entry);
        };
    } else if (dtypes !== undefined) {
        const list = Object.freeze(dtypes.map(dtypeEntry));
        entries = (dtype) => list.find((entry) => entry.storage === dtype) ?? null;
    }
    const kernel = Object.freeze({
        op,
        backend,
        name,
        version,
        // dtype name -> { storage, compute, accumulate } or null; null for "every dtype".
        "dtypes": entries,
        "requires": Object.freeze([...requires]),
        supports,
        cost,
        // The inputs (positions) it reads packed where the device holds them so: the node then
        // has `packed`, position -> bits (core/runtime/executable/packed-reads.js).
        "packed": Object.freeze([...packed]),
        create
    });
    names.add(name);
    const byOp = registry.get(backend) ?? new Map();
    byOp.set(op, [...(byOp.get(op) ?? []), kernel]);
    registry.set(backend, byOp);
    return kernel;
}

// The kernels of a backend (for one op, or all), with those it inherits (see inheritKernels()).
export function listKernels(backend, op) {
    const byOp = registry.get(backend);
    const own = byOp === undefined ? [] : (op === undefined ? [...byOp.values()].flat() : (byOp.get(op) ?? []));
    return inherited.has(backend) ? [...own, ...listKernels(inherited.get(backend), op)] : own;
}

// True if a kernel takes results of this dtype (kernelTakes()) and the device has what the kernel
// requires. Says nothing about shapes: that is the kernel's `supports`.
export function kernelUsable(kernel, dtype, device) {
    return kernelTakes(kernel, dtype, device) !== null && kernel.requires.every((feature) => device.features.has(feature));
}

// The general kernels of a backend for an op with results of `dtype` on a device: those usable
// there (kernelUsable()) that take every shape (no `supports`). They are what a compiler counts on
// before shapes are known: which composite ops it keeps, where work runs, what a step lacks.
export function generalKernels(backend, op, dtype, device) {
    return listKernels(backend, op).filter((kernel) => kernel.supports === null && kernelUsable(kernel, dtype, device));
}

// The node as a kernel sees it on a device: cast around (kernelTakes()) or as it is.
export function kernelNode(kernel, node, device) {
    return nodeAs(node, kernelTakes(kernel, node.output.dtype, device).as);
}

/**
 * Picks the kernel for a node: among the kernels of the backend that take the node's dtype,
 * whose required features the device has and whose `supports` accepts the node (as the kernel
 * sees it: kernelNode()), the one with the lowest cost. Ties go to the alphabetically first
 * name, so the choice does not depend on the order in which kernels were registered.
 * - node:      { op, attrs, inputs: [{ shape, dtype }], output: { shape, dtype } }
 * - overrides: op -> kernel name, to force a choice (for debugging)
 */
export function selectKernel(node, backend, device, overrides = {}) {
    const all = listKernels(backend, node.op);
    const candidates = all.filter((kernel) => kernelUsable(kernel, node.output.dtype, device)
        && (kernel.supports === null || kernel.supports(kernelNode(kernel, node, device), device)));

    const forced = overrides[node.op];
    if (forced !== undefined) {
        const kernel = candidates.find((candidate) => candidate.name === forced);
        if (!kernel) {
            throw new Error(`Kernel "${forced}" cannot run op "${node.op}" here. Kernels that can: ${candidates.map((candidate) => candidate.name).join(", ") || "none"}.`);
        }
        return kernel;
    }
    if (candidates.length === 0) {
        throw new Error(`Backend "${backend}" has no kernel for op "${node.op}" with dtype ${node.output.dtype}.`);
    }
    let best = null;
    let bestCost = Infinity;
    for (const kernel of [...candidates].sort((a, b) => (a.name < b.name ? -1 : 1))) {
        // An estimate that is not a number counts as the worst one, so a kernel is always found.
        const given = kernel.cost(kernelNode(kernel, node, device), device);
        const estimate = typeof given === "number" && !Number.isNaN(given) ? given : Infinity;
        if (best === null || estimate < bestCost) {
            best = kernel;
            bestCost = estimate;
        }
    }
    return best;
}
