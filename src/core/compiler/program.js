// First part of compiling a step: from the graph to a *program*, a flat list of instructions
// that computes exactly what the step needs. See "Compilation pipeline" in
// docs/plans/core-architecture.md (steps 1 and 2).
//
// While the program is built, it is simplified. All simplifications are exact: the program
// gives the results of running the graph as it is, value for value, for every dtype,
// including -0 and NaN. One thing is outside that promise: *which* NaN. JavaScript does not
// define the bits of a NaN that a calculation stores in a typed array, so a NaN that an op
// passes on unchanged here (x * 1) may differ in its payload bits from the NaN the
// interpreter calculates. Tensor.bytes() can show that; no value comparison can.
// - Only nodes that the step's fetches and assignments depend on are kept.
// - Duplicate work is merged: two nodes with the same op, attributes and inputs become one.
// - Work on constants is done now instead of at every step (constant folding).
// - Ops that do nothing are removed: x * 1, x / 1, x - 0, a cast to the same dtype, a reshape
//   to the same shape, a transpose that undoes another, -(-x).
//
// A program has
// - values:       [{ kind, shape, dtype, ... }] where kind is "input" (name), "constant" (data),
//                 "variable" (name) or "computed"; shapes may contain BATCH
// - instructions: [{ op, attrs, inputs: [value index], output: value index, scopes }]
// - fetches:      [value index]
// - assigns:      [{ variable, value: value index }]

import { getDType } from "../dtype.js";
import { BATCH } from "../graph/batch.js";
import { sameShape, sizeOf } from "../graph/shape.js";
import { transposeAxes } from "../../ops/definitions/shape.js";
import { getOp, requireCurrentVersion } from "../../ops/registry.js";
import { getReferenceKernel } from "../../ops/reference/index.js";
import { neededNodes } from "../runtime/interpreter.js";

// Constants up to this many elements are computed while compiling.
const FOLD_LIMIT = 4096;

const formatNumber = (value) => (Object.is(value, -0) ? "-0" : String(value));

// A string that is equal for equal attributes.
function attributeKey(attrs) {
    return Object.keys(attrs).sort().map((name) => {
        const value = attrs[name];
        const text = Array.isArray(value) ? `[${value.map((item) => (item === BATCH ? "B" : item)).join(",")}]` : String(value);
        return `${name}=${text}`;
    }).join(";");
}

export function buildProgram(graph, { fetches = [], assigns = [] }) {
    const needed = neededNodes(fetches, assigns);
    needed.forEach(requireCurrentVersion);
    const values = [];
    const instructions = [];
    // Graph value -> program value index.
    const indexOf = new Map();
    // Key of an instruction or leaf -> the value index that already holds its result.
    const known = new Map();
    // Value index -> the instruction that computes it.
    const producer = new Map();

    const addValue = (value) => values.push(value) - 1;
    const isConstant = (index) => values[index].kind === "constant";
    const isScalar = (index, number) => isConstant(index) && values[index].data.length === 1 && Object.is(values[index].data[0], number);
    const sameAs = (output, index) => sameShape(output.shape, values[index].shape) && output.dtype === values[index].dtype;

    const addConstant = (data, shape, dtype) => {
        // Small constants with equal contents are merged.
        const key = data.length <= 16 ? `constant:${dtype}:[${shape.join(",")}]:${Array.from(data, formatNumber).join(",")}` : null;
        if (key !== null && known.has(key)) {
            return known.get(key);
        }
        const index = addValue({ "kind": "constant", "shape": shape, dtype, data });
        if (key !== null) {
            known.set(key, index);
        }
        return index;
    };

    // Returns the index of an existing value if the op does nothing, a replacement
    // { op, attrs, inputs } if it can be said more simply, or null.
    const simplify = (op, attrs, inputs, output) => {
        const [a, b] = inputs;
        switch (op) {
            case "mul":
                if (isScalar(b, 1) && sameAs(output, a)) {
                    return a;
                }
                return isScalar(a, 1) && sameAs(output, b) ? b : null;
            case "div":
                return isScalar(b, 1) && sameAs(output, a) ? a : null;
            case "sub":
                // Not x + 0: that turns -0 into 0.
                return isScalar(b, 0) && sameAs(output, a) ? a : null;
            case "neg": {
                const inner = producer.get(a);
                // Not for packed dtypes: they saturate, so -(-x) is not always x.
                return inner?.op === "neg" && !getDType(output.dtype).packed && sameAs(output, inner.inputs[0]) ? inner.inputs[0] : null;
            }
            case "cast":
            case "broadcastTo":
            case "stopGradient":
                return sameAs(output, a) ? a : null;
            case "reshape": {
                if (sameAs(output, a)) {
                    return a;
                }
                const inner = producer.get(a);
                return inner?.op === "reshape" ? { op, attrs, "inputs": [inner.inputs[0]] } : null;
            }
            case "transpose": {
                const inner = producer.get(a);
                if (inner?.op !== "transpose") {
                    return null;
                }
                const rank = output.shape.length;
                const outerAxes = transposeAxes(attrs.axes, rank);
                const innerAxes = transposeAxes(inner.attrs.axes, rank);
                // Result dimension d is input dimension innerAxes[outerAxes[d]].
                const undone = outerAxes.every((axis, dimension) => innerAxes[axis] === dimension);
                return undone ? inner.inputs[0] : null;
            }
            default:
                return null;
        }
    };

    // Computes an instruction on constants now. Returns the new constant, or null.
    const fold = (op, attrs, inputs, output) => {
        const foldable = inputs.length > 0
            && inputs.every(isConstant)
            && !output.shape.includes(BATCH)
            && sizeOf(output.shape) <= FOLD_LIMIT;
        if (!foldable) {
            return null;
        }
        const result = { "shape": [...output.shape], "dtype": output.dtype };
        let data = getReferenceKernel(op)(inputs.map((index) => values[index]), attrs, result);
        const { packed } = getDType(output.dtype);
        if (packed) {
            data = packed.quantize(data);
        } else if (inputs.some((index) => values[index].data === data)) {
            data = data.slice();   // the kernel passed an input through
        }
        return addConstant(data, [...output.shape], output.dtype);
    };

    const assigned = [];
    for (const node of graph.nodes) {
        if (!needed.has(node)) {
            continue;
        }
        const [output] = node.outputs;
        switch (node.op) {
            case "input": {
                const key = `input:${node.attrs.name}`;
                if (!known.has(key)) {
                    known.set(key, addValue({ "kind": "input", "name": node.attrs.name, "shape": node.attrs.shape, "dtype": node.attrs.dtype }));
                }
                indexOf.set(output, known.get(key));
                continue;
            }
            case "constant":
                indexOf.set(output, addConstant(node.attrs.value, node.attrs.shape, node.attrs.dtype));
                continue;
            case "read": {
                // Every read in a step sees the same value, so they are all one value.
                const key = `variable:${node.attrs.variable}`;
                if (!known.has(key)) {
                    known.set(key, addValue({ "kind": "variable", "name": node.attrs.variable, "shape": output.shape, "dtype": output.dtype }));
                }
                indexOf.set(output, known.get(key));
                continue;
            }
            case "assign":
                assigned.push({ "variable": node.attrs.variable, "value": indexOf.get(node.inputs[0]) });
                continue;
            default:
        }

        let description = { "op": node.op, "attrs": node.attrs, "inputs": node.inputs.map((input) => indexOf.get(input)) };
        let existing = null;
        // A simplification can enable another (a reshape of a reshape of a reshape).
        for (;;) {
            const simpler = simplify(description.op, description.attrs, description.inputs, output);
            if (simpler === null) {
                break;
            }
            if (typeof simpler === "number") {
                existing = simpler;
                break;
            }
            description = simpler;
        }
        if (existing === null) {
            existing = fold(description.op, description.attrs, description.inputs, output);
        }
        const key = `${description.op}@${node.version}(${description.inputs.join(",")}){${attributeKey(description.attrs)}}`;
        if (existing === null && known.has(key)) {
            existing = known.get(key);
        }
        if (existing !== null) {
            indexOf.set(output, existing);
            continue;
        }

        const index = addValue({ "kind": "computed", "shape": output.shape, "dtype": output.dtype });
        const instruction = {
            "op": description.op,
            "version": node.version,
            "attrs": description.attrs,
            "inputs": description.inputs,
            "output": index,
            "passthrough": getOp(description.op, node.version).passthrough,
            "elementwise": getOp(description.op, node.version).elementwise,
            "scopes": node.scope === null ? [] : [node.scope]
        };
        instructions.push(instruction);
        producer.set(index, instruction);
        known.set(key, index);
        indexOf.set(output, index);
    }

    return removeUnused({
        values,
        instructions,
        "fetches": fetches.map((fetch) => indexOf.get(fetch)),
        "assigns": assigned
    });
}

// Simplification can leave instructions whose result nothing uses any more.
function removeUnused(program) {
    const used = new Set([...program.fetches, ...program.assigns.map((assign) => assign.value)]);
    const kept = [];
    for (let i = program.instructions.length - 1; i >= 0; i--) {
        const instruction = program.instructions[i];
        if (used.has(instruction.output)) {
            instruction.inputs.forEach((input) => used.add(input));
            kept.unshift(instruction);
        }
    }
    return { ...program, "instructions": kept };
}
