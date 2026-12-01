// "wasm" kernels of the composite ops of normalization (ops/definitions/composite/normalize.js):
// variance, normalize and normalizeGrad, in WebAssembly SIMD (normalize-text.js), for float32 and
// float64, bit for bit the "js" kernels' (backend/js/kernels/normalize.js). They take the two
// layouts that the normalization layers make: groups that are rows (the last axes reduced, as
// LayerNormalization does) and groups that are columns (the leading axes reduced, as
// BatchNormalization does for each channel); and operands that broadcast to x as a matrix of
// groups by elements (a value per element of a group, per group, or one for all). Other forms run
// on the "js" kernels.
//
// Each kernel is a job (backend/js/threads/jobs.js) whose units are the groups, which the
// device's threads share where it has several: a group's sums are one thread's, in order.

import { normalizeAxes } from "../../../core/graph/shape.js";
import "../../../ops/definitions/index.js";
import { broadcastSteps } from "../../../ops/reference/util.js";
import { defineJob } from "../../js/threads/jobs.js";
import { runJob } from "../../js/threads/run.js";
import { registerKernel } from "../../kernels.js";
import { compileModule } from "../assembler/index.js";
import { exportsOf } from "../threads.js";
import { OPERANDS, groupStateBytes, lanesOfDType, normalizeModuleText } from "./normalize-text.js";

const DTYPES = ["float32", "float64"];
const SIZES = { "float32": 4, "float64": 8 };

// The work of each element of x, in what a multiply-add of the products costs (as measured: on one
// thread, about 0.8, 2.1 and 3.1 ns an element), for the choice between one thread and several.
const WORK = { "variance": 6, "normalize": 16, "normalizeGrad": 24 };

const product = (sizes) => sizes.reduce((a, b) => a * b, 1);

/**
 * x of `shape`, reduced over `axes`, as a matrix of groups by elements: { kind, groups, size, a, b },
 * element j of group g at g * a + j * b, the groups "rows" or "columns"; or null where they are
 * neither. Axes of size 1 do not count.
 */
export function layoutOf(shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const varying = shape.map((_, axis) => axis).filter((axis) => shape[axis] !== 1).map((axis) => reduced.has(axis));
    const groups = product(shape.filter((_, axis) => !reduced.has(axis)));
    const size = product(shape.filter((_, axis) => reduced.has(axis)));
    // Rows: no kept axis after a reduced one. Columns: no reduced axis after a kept one.
    if (varying.every((isReduced, index) => !isReduced || varying.slice(index).every(Boolean))) {
        return { "kind": "rows", groups, size, "a": size, "b": 1 };
    }
    if (varying.every((isReduced, index) => isReduced || !varying.slice(index).some(Boolean))) {
        return { "kind": "columns", groups, size, "a": 1, "b": groups };
    }
    return null;
}

/**
 * The strides { a, b } of an operand of `shape`, broadcast to x of `xShape` reduced over `axes`:
 * its element for element j of group g is at g * a + j * b; or null where it is not.
 */
export function stridesOf(shape, xShape, axes) {
    const reduced = new Set(normalizeAxes(axes, xShape.length));
    const steps = broadcastSteps(shape, xShape);
    // Each axis's stride in the numbering of groups or of a group's elements.
    const strides = new Array(xShape.length);
    const next = { "true": 1, "false": 1 };
    for (let axis = xShape.length - 1; axis >= 0; axis--) {
        const key = String(reduced.has(axis));
        strides[axis] = next[key];
        next[key] *= xShape[axis];
    }
    const factor = { "true": null, "false": null };
    for (let axis = xShape.length - 1; axis >= 0; axis--) {
        if (xShape[axis] === 1) {
            continue;
        }
        const key = String(reduced.has(axis));
        factor[key] ??= steps[axis] / strides[axis];
        if (steps[axis] !== factor[key] * strides[axis]) {
            return null;
        }
    }
    return { "a": factor.false ?? 0, "b": factor.true ?? 0 };
}

// The inputs of each op that broadcast to x (the others have its shape), and those that must be
// one value per group (normalizeGrad's mean and variance, which it reads once per group).
const BROADCAST = { "variance": [], "normalize": ["scale", "offset"], "normalizeGrad": ["scale", "mean", "variance"] };
const PER_GROUP = new Set(["mean", "variance"]);

/**
 * How a node's operands are read: name -> { a, b } in elements, for x, the inputs and "out"; or
 * null where these kernels do not take its form.
 */
function readingOf({ op, attrs, inputs }) {
    const x = inputs[0].shape;
    const layout = layoutOf(x, attrs.axes);
    if (layout === null) {
        return null;
    }
    const reading = { "layout": layout };
    const names = OPERANDS[op].filter((name) => name !== "out");
    for (const [index, name] of names.entries()) {
        if (!BROADCAST[op].includes(name)) {
            reading[name] = { "a": layout.a, "b": layout.b };
            continue;
        }
        const strides = stridesOf(inputs[index].shape, x, attrs.axes);
        if (strides === null || (PER_GROUP.has(name) && strides.b !== 0)) {
            return null;
        }
        reading[name] = strides;
    }
    // variance's result is a value per group; the others' are of the shape of x.
    reading.out = op === "variance" ? { "a": 1, "b": 0 } : { "a": layout.a, "b": layout.b };
    return reading;
}

// How a block loads an operand's lanes: x and the result are never "same" (a group of their own
// in each lane).
function modeOf(name, { a }) {
    if (a === 1) {
        return "next";
    }
    return a === 0 && !["x", "gradient", "out"].includes(name) ? "same" : "strided";
}

// True if the kernels take a node: float32 or float64 throughout, in a form readingOf() takes.
// While a step compiles, the batch dimension is not a number yet; then only the dtypes are
// looked at, and the form when the kernel is chosen for a batch size (the "js" kernels take
// every form).
function supports(node) {
    const { dtype } = node.output;
    if (!DTYPES.includes(dtype) || !node.inputs.every((input) => input.dtype === dtype)) {
        return false;
    }
    const shapes = [node.output, ...node.inputs].map((value) => value.shape);
    return !shapes.every((shape) => shape.every((dimension) => typeof dimension === "number")) || readingOf(node) !== null;
}

// Where the groups are columns, the threads take 16 of them at a time: the state of 16 groups is a
// whole number of cache lines (STATE_ALIGNMENT), and so are 16 float32 elements of a row, so that
// no two threads write to one line on every row.
const COLUMN_GRAIN = 16;
const STATE_ALIGNMENT = 64;

/**
 * A job of normalization: { key, lanes, groups, size, epsilon, state, operands, work }: the address
 * of the groups' state in scratch memory (for "columns"), and the functions' arguments after it
 * (each operand's byte address, then its strides in bytes). Its units are the groups, in blocks of
 * `lanes`, and one at a time where fewer are left.
 */
for (const [kind, grain] of [["wasm.normalize.rows", 4], ["wasm.normalize.columns", COLUMN_GRAIN]]) {
    defineJob(kind, {
        grain,
        "units": (job) => job.groups,
        "work": (job) => job.work,
        "run": (job, start, end) => {
            const exports = exportsOf(job.key);
            const whole = start + Math.floor((end - start) / job.lanes) * job.lanes;
            if (whole > start) {
                exports[`block${job.lanes}`](start, whole, job.size, job.epsilon, job.state, ...job.operands);
            }
            if (end > whole) {
                exports.block1(whole, end, job.size, job.epsilon, job.state, ...job.operands);
            }
        }
    });
}

function create(node, device) {
    const { op } = node;
    const { dtype } = node.output;
    const bytes = SIZES[dtype];
    const reading = readingOf(node);
    const names = OPERANDS[op];
    const modes = Object.fromEntries(names.map((name) => [name, modeOf(name, reading[name])]));
    const { kind, groups, size } = reading.layout;
    const key = device.instanceKey(compileModule(normalizeModuleText({ op, dtype, modes, "layout": kind, "shared": device.shared })));
    const job = {
        key, "lanes": lanesOfDType(dtype), groups, size, "epsilon": node.attrs.epsilon ?? 0, "state": 0,
        "operands": names.flatMap((name) => [0, reading[name].a * bytes, reading[name].b * bytes]),
        "work": WORK[op] * groups * size
    };
    return {
        // Where the groups are columns, their state, which the threads share by group, from a
        // multiple of STATE_ALIGNMENT.
        "scratch": kind === "columns" ? groups * groupStateBytes(op, dtype) + STATE_ALIGNMENT : 0,
        "run": (inputs, output, scratch) => {
            job.state = Math.ceil((scratch?.byteOffset ?? 0) / STATE_ALIGNMENT) * STATE_ALIGNMENT;
            inputs.forEach((input, index) => {
                job.operands[3 * index] = input.data.byteOffset;
            });
            job.operands[3 * inputs.length] = output.data.byteOffset;
            return runJob(device, `wasm.normalize.${kind}`, job, output.data);
        }
    };
}

for (const op of ["variance", "normalize", "normalizeGrad"]) {
    registerKernel({
        op, "backend": "wasm", "name": `wasm.${op}.simd`, "dtypes": DTYPES, supports,
        // Cheaper than the "js" kernels (0.25).
        "cost": () => 0.1,
        create
    });
}
