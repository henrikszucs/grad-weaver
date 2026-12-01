// The JavaScript emitter of the kernel generator: turns a fused group of element-wise
// instructions into one JavaScript function with a single loop, over a range of the elements, so
// that the threads of a device's pool (threads/) can share them: each element is computed on its
// own, so any split gives the same results. Workers get each function's source once, and compile
// it themselves.
//
// The generated code gives bit-for-bit the results of running the instructions one by one
// with the reference kernels. The reference stores every intermediate result in a typed
// array, which rounds it (to float32, say) or wraps it (to int8). The generated code keeps
// intermediates in local variables, so it applies the same rounding or wrapping explicitly.

import { sameShape, sizeOf } from "../../core/graph/shape.js";
import { getDType } from "../../core/dtype/index.js";
import { broadcastMap, wrapsAt32Bits } from "../../ops/reference/util.js";
import { defineJob, SHARED } from "./threads/jobs.js";
import { runJob } from "./threads/run.js";

// What storing a number in a typed array of each dtype does to it, as an expression.
const STORE = {
    "float64": (e) => e,
    "float32": (e) => `Math.fround(${e})`,
    "int32": (e) => `(${e} | 0)`,
    "int16": (e) => `(${e} << 16 >> 16)`,
    "int8": (e) => `(${e} << 24 >> 24)`,
    "uint32": (e) => `(${e} >>> 0)`,
    "uint16": (e) => `(${e} & 65535)`,
    "uint8": (e) => `(${e} & 255)`,
    // Only produced by comparisons, selections between booleans, and casts.
    "bool": (e) => e
};
if (typeof Math.f16round === "function") {
    STORE.float16 = (e) => `Math.f16round(${e})`;
}

// The expression of each op, from the expressions of its operands (always plain identifiers)
// and the dtype of its result. An op that needs statements first adds them to `lines`, with
// local names that start with `name`, the name of its result.
const EXPRESSION = {
    "add": ([a, b]) => `${a} + ${b}`,
    "sub": ([a, b]) => `${a} - ${b}`,
    "mul": ([a, b], dtype) => (wrapsAt32Bits(dtype) ? `Math.imul(${a}, ${b})` : `${a} * ${b}`),
    "div": ([a, b]) => `${a} / ${b}`,
    "greater": ([a, b]) => `(${a} > ${b} ? 1 : 0)`,
    "maximum": ([a, b]) => `Math.max(${a}, ${b})`,
    "minimum": ([a, b]) => `Math.min(${a}, ${b})`,
    "neg": ([a]) => `-${a}`,
    "abs": ([a]) => `Math.abs(${a})`,
    "relu": ([a]) => `(${a} < 0 ? 0 : ${a})`,
    "sqrt": ([a]) => `Math.sqrt(${a})`,
    "exp": ([a]) => `Math.exp(${a})`,
    "log": ([a]) => `Math.log(${a})`,
    "tanh": ([a]) => `Math.tanh(${a})`,
    "select": ([condition, a, b]) => `(${condition} ? ${a} : ${b})`,
    "cast": ([a]) => a,
    // The decomposition of sigmoid (ops/definitions/composite/softmax.js), rounded where it
    // stores values.
    "sigmoid": ([a], dtype, name, lines) => {
        const store = STORE[dtype];
        lines.push(`    const ${name}s = ${store(`Math.exp(-Math.abs(${a}))`)};`, `    const ${name}t = ${store(`${name}s + 1`)};`);
        return `(${a} > 0 ? ${store(`1 / ${name}t`)} : ${store(`${name}s / ${name}t`)})`;
    }
};

// Composite ops whose code above holds only where every operand has the result's dtype (the
// dtypes inside their decomposition differ otherwise).
const SAME_DTYPE = new Set(["sigmoid"]);

// quantize for float32 operands, as the reference kernel calculates it: the quotient rounded to
// float32, then to the nearest integer (halfway cases to the even one), saturated; NaN gives 0.
EXPRESSION.quantize = ([x, scale], dtype, name, lines) => {
    const { bits, signed } = getDType(dtype);
    const smallest = signed ? -(2 ** (bits - 1)) : 0;
    const largest = signed ? 2 ** (bits - 1) - 1 : 2 ** bits - 1;
    lines.push(`    const ${name}q = Math.fround(${x} / ${scale});`, `    const ${name}r = Math.round(${name}q);`);
    return `(${name}q !== ${name}q ? 0 : Math.min(${largest}, Math.max(${smallest}, ${name}r - ${name}q === 0.5 && ${name}r % 2 !== 0 ? ${name}r - 1 : ${name}r)))`;
};

// Generating code needs `new Function`, which a strict content security policy forbids.
let allowed = null;
export function canGenerate() {
    if (allowed === null) {
        try {
            allowed = new Function("return 1")() === 1;
        } catch {
            allowed = false;
        }
    }
    return allowed;
}

// True if this emitter has code for an instruction.
export function canEmit(instruction, program) {
    const dtype = program.values[instruction.output].dtype;
    return Object.hasOwn(EXPRESSION, instruction.op) && Object.hasOwn(STORE, dtype) && !getDType(dtype).packed
        && (!SAME_DTYPE.has(instruction.op) || instruction.inputs.every((input) => program.values[input].dtype === dtype))
        && (instruction.op !== "quantize" || instruction.inputs.every((input) => program.values[input].dtype === "float32"));
}

// Generated functions, by their source: { kernel, key }; equal groups share one function. The
// oldest are dropped beyond a limit, so that building many models does not keep every function
// alive. `key` names the source for the threads of a pool (see functionOf()).
const cache = new Map();
const CACHE_LIMIT = 512;
let sources = 0;
// key -> the function of a source on this thread: on the calling thread, registered by each run
// that shares its work; on a worker, compiled from what the pool shared, on first use.
const functions = new Map();

const compile = (source) => new Function("I", "M", "O", "start", "end", `"use strict";\n${source}`);

function functionOf(key) {
    let kernel = functions.get(key);
    if (kernel === undefined) {
        kernel = compile(SHARED.get(key));
        functions.set(key, kernel);
    }
    return kernel;
}

/**
 * A fused group's job: { key, inputs, maps, outputs, count, work }, its typed arrays, the elements
 * of its result, and the work they are (elements times the group's ops). Its units are elements,
 * in grains of 256, so that two threads rarely write to one cache line.
 */
defineJob("elementwise", {
    "grain": 256,
    "units": (job) => job.count,
    "work": (job) => job.work,
    "run": (job, start, end) => functionOf(job.key)(job.inputs, job.maps, job.outputs, start, end)
});

/**
 * Generates the kernel of a fused group for concrete shapes.
 * - group:  a fused unit (see compiler/fusion.js)
 * - values: the program's values
 * - shapes: value index -> concrete shape
 * - device: the device it runs on; where it has a pool of threads, they share large groups
 * Returns { run(inputs, outputs), source }: `inputs` and `outputs` are arrays of typed arrays,
 * in the order of group.inputs and group.outputs. run() returns a Promise where the device's
 * threads compute and are waited for asynchronously (threads/pool.js), and nothing otherwise.
 */
export function emitElementwise(group, values, shapes, device = null) {
    const pool = device?.pool ?? null;
    const resultShape = shapes[group.members[0].output];
    const count = sizeOf(resultShape);
    const lines = [];
    const maps = [];
    // Value index -> the identifier or expression that reads its element i.
    const reads = new Map();

    group.inputs.forEach((input, position) => {
        lines.push(`const in${position} = I[${position}];`);
        if (sameShape(shapes[input], resultShape)) {
            reads.set(input, `in${position}[i]`);
        } else if (sizeOf(shapes[input]) === 1) {
            // A single value for every element: read once, before the loop.
            lines.push(`const s${position} = in${position}[0];`);
            reads.set(input, `s${position}`);
        } else {
            // Any other broadcast: an index map says which input element each result element uses.
            maps[position] = broadcastMap(shapes[input], resultShape);
            if (pool !== null) {
                // On shared memory, so that a job of the pool's threads does not copy it.
                const shared = new Int32Array(new SharedArrayBuffer(maps[position].byteLength));
                shared.set(maps[position]);
                maps[position] = shared;
            }
            lines.push(`const map${position} = M[${position}];`);
            reads.set(input, `in${position}[map${position}[i]]`);
        }
    });
    group.outputs.forEach((_, position) => lines.push(`const out${position} = O[${position}];`));

    // Results are numbered by their place in the group, not by their place in the program,
    // so that equal groups of different programs give the same source.
    const local = new Map(group.members.map((member, position) => [member.output, `v${position}`]));
    lines.push("for (let i = start; i < end; i++) {");
    for (const member of group.members) {
        const dtype = values[member.output].dtype;
        let expression = EXPRESSION[member.op](member.inputs.map((input) => reads.get(input)), dtype, local.get(member.output), lines);
        // A cast to bool is a test, not a rounding.
        expression = member.op === "cast" && dtype === "bool" ? `(${expression} !== 0 ? 1 : 0)` : STORE[dtype](expression);
        lines.push(`    const ${local.get(member.output)} = ${expression};`);
        reads.set(member.output, local.get(member.output));
    }
    group.outputs.forEach((output, position) => lines.push(`    out${position}[i] = ${local.get(output)};`));
    lines.push("}");

    const source = lines.join("\n");
    let entry = cache.get(source);
    if (!entry) {
        entry = { "kernel": compile(source), "key": `generated/${++sources}` };
        if (cache.size >= CACHE_LIMIT) {
            const [, dropped] = cache.entries().next().value;
            cache.delete(cache.keys().next().value);
            functions.delete(dropped.key);
        }
        cache.set(source, entry);
    }
    const { kernel, key } = entry;
    if (pool === null) {
        return { "run": (inputs, outputs) => kernel(inputs, maps, outputs, 0, count), source };
    }
    // The pool's workers get the source once; runJob() decides whether a run is worth sharing.
    pool.share(key, source);
    const job = { key, "inputs": null, maps, "outputs": null, count, "work": count * group.members.length };
    return {
        "run": (inputs, outputs) => {
            // The pool copies an array that is not on shared memory for every job ("js" keeps its
            // variables and the batches it is fed elsewhere), which costs about what the few
            // operations of an element do: only single values are worth it.
            if (!inputs.every((input) => input.buffer instanceof SharedArrayBuffer || input.length === 1)) {
                kernel(inputs, maps, outputs, 0, count);
                return undefined;
            }
            functions.set(key, kernel);
            job.inputs = inputs;
            job.outputs = outputs;
            // A Promise where the threads are waited for asynchronously (threads/pool.js).
            const done = runJob(device, "elementwise", job, outputs[0]);
            return done instanceof Promise ? done : undefined;
        },
        source
    };
}
