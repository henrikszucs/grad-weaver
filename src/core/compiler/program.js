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
// Composite ops (ops/definitions/composite.js) that the backend cannot run itself are lowered:
// replaced by their decomposition, op by op, which goes through the same simplifications. The
// interpreter runs the decomposition too, so lowering changes no result. A composite op whose
// inputs are all constants is lowered as well, so that it is folded.
//
// A program has
// - values:       [{ kind, shape, dtype, ... }] where kind is "input" (name), "constant" (data),
//                 "variable" (name) or "computed"; shapes may contain BATCH
// - instructions: [{ op, attrs, inputs: [value index], output: value index, scopes }]
// - fetches:      [value index]
// - assigns:      [{ variable, value: value index }]

import { getDType, sameDType } from "../dtype.js";
import { BATCH } from "../graph/batch.js";
import { createBuilder } from "../graph/builder.js";
import { Graph } from "../graph/graph.js";
import { formatShape, sameShape, sizeOf } from "../graph/shape.js";
import { transposeAxes } from "../../ops/definitions/shape.js";
import { getOp, requireCurrentVersion } from "../../ops/registry.js";
import { getReferenceKernel, hasReferenceKernel } from "../../ops/reference/index.js";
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

/**
 * Builds the program of a step.
 * - lower(description): true if a composite op must be lowered, because the backend has no
 *   kernel for it. `description` is { op, attrs, inputs: [{ shape, dtype }], output: { shape,
 *   dtype } }; shapes may hold BATCH. By default nothing is lowered.
 */
export function buildProgram(graph, { fetches = [], assigns = [] }, { lower = () => false } = {}) {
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

    // True if an op on these inputs is computed while compiling.
    const foldable = (inputs, output) => inputs.length > 0
        && inputs.every(isConstant)
        && !output.shape.includes(BATCH)
        && sizeOf(output.shape) <= FOLD_LIMIT;

    // Computes an instruction on constants now. Returns the new constant, or null.
    const fold = (op, attrs, inputs, output) => {
        if (!foldable(inputs, output) || !hasReferenceKernel(op)) {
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

    // Adds the work of an op on program values: simplified, computed now if its inputs are
    // constants, merged with equal work, or lowered if it is a composite op the backend cannot
    // run. Returns the index of the value that holds its result.
    const add = (op, version, attrs, inputs, output, scope) => {
        const definition = getOp(op, version);
        if (definition.decompose !== null) {
            const description = { op, attrs, "inputs": inputs.map((index) => ({ "shape": values[index].shape, "dtype": values[index].dtype })), "output": { "shape": output.shape, "dtype": output.dtype } };
            if (foldable(inputs, output) || lower(description)) {
                return lowered(definition, attrs, inputs, output, scope);
            }
        }
        let description = { op, attrs, inputs };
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
        const key = `${description.op}@${version}(${description.inputs.join(",")}){${attributeKey(description.attrs)}}`;
        if (existing === null && known.has(key)) {
            existing = known.get(key);
        }
        if (existing !== null) {
            return existing;
        }

        const index = addValue({ "kind": "computed", "shape": output.shape, "dtype": output.dtype });
        const instruction = {
            "op": description.op,
            version,
            "attrs": description.attrs,
            "inputs": description.inputs,
            "output": index,
            "passthrough": getOp(description.op, version).passthrough,
            "elementwise": getOp(description.op, version).elementwise,
            "scopes": scope === null ? [] : [scope]
        };
        instructions.push(instruction);
        producer.set(index, instruction);
        known.set(key, index);
        return index;
    };

    // A composite op as its decomposition: built on placeholders that stand for its inputs, then
    // added op by op (a composite op inside it is lowered or kept in turn). The work keeps the
    // composite op's scope, the layer it belongs to.
    const lowered = (definition, attrs, inputs, output, scope) => {
        const scratch = new Graph();
        const ops = createBuilder(scratch);
        const placeholders = inputs.map((index, position) => ops.input(`input${position}`, [...values[index].shape], values[index].dtype));
        const produced = definition.decompose(ops, placeholders, attrs);
        const result = Array.isArray(produced) ? produced[0] : produced;
        if (!sameShape(result.shape, output.shape) || !sameDType(result.dtype, output.dtype)) {
            throw new Error(`The decomposition of op "${definition.name}" gives ${formatShape(result.shape)} of ${result.dtype}, but the op ${formatShape(output.shape)} of ${output.dtype}.`);
        }
        const local = new Map(placeholders.map((placeholder, position) => [placeholder, inputs[position]]));
        for (const inner of scratch.nodes) {
            const [value] = inner.outputs;
            if (inner.op === "constant") {
                local.set(value, addConstant(inner.attrs.value, inner.attrs.shape, inner.attrs.dtype));
            } else if (inner.op !== "input") {
                if (inner.op === "read" || inner.op === "assign") {
                    throw new Error(`The decomposition of op "${definition.name}" may not read or assign variables.`);
                }
                local.set(value, add(inner.op, inner.version, inner.attrs, inner.inputs.map((input) => local.get(input)), value, scope));
            }
        }
        return local.get(result);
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

        indexOf.set(output, add(node.op, node.version, node.attrs, node.inputs.map((input) => indexOf.get(input)), output, node.scope));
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
