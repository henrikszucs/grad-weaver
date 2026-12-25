// One pass of an ONNX graph translated into GradWeaver's ops (index.js runs it for the training
// pass and the inference pass, into one graph): each ONNX value is a record, { kind: "tensor",
// tensor } of the graph, a constant (fold.js), or { kind: "weight", name, permutation } of an
// initializer not read yet, so that a Transpose of it costs nothing and a convolution's kernel is
// made a variable in our layout once (weights.js). A node whose inputs are all known is evaluated
// at import: by fold.js, else with the reference kernels (run()); any other is put into the graph
// by its entry in the table (ops/), with what it is given here (contextOf()); a value may carry
// the file's layout as a permutation of its own (layout.js), which the element-wise ops keep.

import { batchFactor, isBatch } from "../../../core/graph/batch.js";
import { run } from "../../../core/runtime/interpreter.js";
import { VALUES } from "../../../core/tensor/index.js";
import { constantOf, foldOp } from "./fold.js";
import { fileShape, LAYOUT_FREE, moved, throughLayout, toFirst, toLast } from "./layout.js";
import { composed, identity, isIdentity } from "./weights.js";

// int32's range, which a constant of ONNX's int64 is clamped to where it enters the graph.
const INT32 = [-(2 ** 31), 2 ** 31 - 1];

/** The error of an ONNX node that cannot be imported, named by its node. */
const cannotImport = (node, what, cause) => new TypeError(`Importing ONNX: node "${node.name || node.outputs[0]}" (${node.op}) ${what}.`, cause === undefined ? undefined : { cause });

// The ops evaluated at import whatever their inputs (Shape needs only a shape), and those never.
const SHAPES = new Set(["Shape", "Size"]);
const NEVER = new Set(["Dropout", "RandomUniform", "RandomNormal", "RandomUniformLike", "RandomNormalLike", "Multinomial", "Bernoulli"]);

export class PassTranslation {
    values = new Map();

    /**
     * - graph, ops: the graph and its op builder
     * - weights: the ImportedWeights the passes share; records: name -> the record of each
     *   initializer and model input
     * - training: whether this is the training pass; opset: the file's; batchSize: the value of the
     *   batch size, an int32 scalar of the graph, made when asked; fixedBatch: the batch the
     *   file's inputs were fixed to, or null
     * - table: ONNX op -> its entry (ops/index.js); uses: name -> how many nodes and outputs
     *   read an ONNX value
     */
    constructor({ graph, ops, weights, records, training, opset, batchSize, fixedBatch, table, uses = new Map() }) {
        Object.assign(this, { graph, ops, weights, training, opset, batchSize, fixedBatch, table, uses });
        for (const [name, record] of records) {
            this.values.set(name, record);
        }
    }

    record(name, node) {
        const record = this.values.get(name);
        if (record === undefined) {
            throw cannotImport(node, `reads "${name}", which no node before it gives`);
        }
        return record;
    }

    /** A record as a value of the graph. */
    tensor(record) {
        const { ops } = this;
        if (record.kind === "tensor") {
            return record.view ? ops.reshape(record.tensor, record.view) : record.perm ? moved(this, record.tensor, record.perm) : record.tensor;
        }
        if (record.kind === "weight") {
            return this.weights.read(ops, record.name, record.permutation ?? identity(record.rank));
        }
        const { values, shape } = record;
        const dtype = record.dtype === "int64" ? "int32" : record.dtype;
        if (!values.some(isBatch)) {
            const kept = record.dtype === "int64" ? values.map((value) => Math.min(Math.max(value, INT32[0]), INT32[1])) : values;
            return ops.constant(kept, shape, dtype);
        }
        // A shape that holds the batch: its known parts and the batch size, made one.
        const parts = values.map((value) => (isBatch(value)
            ? ops.reshape(batchFactor(value) === 1 ? this.batchSize() : ops.mul(this.batchSize(), batchFactor(value)), [1])
            : ops.constant([value], [1], "int32")));
        return ops.reshape(ops.cast(parts.length === 1 ? parts[0] : ops.concat(parts, 0), dtype), shape);
    }

    /** x transposed by `permutation`, a transpose it is the result of folded into it. */
    transpose(x, permutation) {
        if (isIdentity(permutation)) {
            return x;
        }
        if (x.node.op === "transpose") {
            const inner = x.node.attrs.axes ?? x.shape.map((_, axis, all) => all.length - 1 - axis);
            const both = composed(inner, permutation);
            return isIdentity(both) ? x.node.inputs[0] : this.ops.transpose(x.node.inputs[0], both);
        }
        return this.ops.transpose(x, permutation);
    }

    /** Translates one ONNX node (read.js), its tensor attributes read already as constants. */
    translate(node) {
        const inputs = node.inputs.map((name) => (name === "" ? null : this.record(name, node)));
        const attr = (name, fallback) => (node.attributes.has(name) ? node.attributes.get(name) : fallback);
        const results = this.#folded(node, inputs, attr) ?? this.#emitted(node, inputs, attr);
        node.outputs.forEach((name, index) => {
            if (name !== "" && results[index] !== undefined) {
                this.values.set(name, results[index]);
            }
        });
    }

    // The results of a node evaluated at import, or null where it is not.
    #folded(node, inputs, attr) {
        const present = inputs.filter((input) => input !== null);
        if (node.op === "Constant") {
            return [constantOfAttributes(node, attr)];
        }
        if (NEVER.has(node.op) || node.domain !== "" && node.domain !== "ai.onnx") {
            return null;
        }
        if (SHAPES.has(node.op) && present[0]?.kind !== "constant") {
            const result = foldOp(node.op, [{ "shape": fileShape(present[0]) }], attr);
            return result === undefined ? null : [result];
        }
        if (present.length === 0 || !present.every((input) => input.kind === "constant")) {
            return null;
        }
        const result = foldOp(node.op, inputs, attr);
        if (result !== undefined) {
            return [result];
        }
        // DequantizeLinear's entry makes its codes a variable, which a run on constants has no store for.
        if (present.some((input) => input.values.some(isBatch)) || this.table[node.op] === undefined || node.op === "DequantizeLinear") {
            return null;
        }
        // Evaluated with the reference kernels: its nodes in the graph on constants, run, and left
        // there unused (a saved model holds only the nodes it needs).
        const emitted = this.#emitted(node, inputs, attr);
        return emitted.map((record) => {
            const tensor = this.tensor(record);
            const [value] = run(this.graph, { "fetches": [tensor] });
            const result = constantOf(value[VALUES], [...tensor.shape], tensor.dtype);
            value.dispose();
            return result;
        });
    }

    // The results of a node put into the graph by its entry in the table, as records.
    #emitted(node, inputs, attr) {
        const entry = this.table[node.op];
        if (entry === undefined) {
            throw cannotImport(node, "has no translation");
        }
        this.graph.scope = node.name || node.op;
        // An element-wise node computes in the layout its operands carry, and gives it on.
        const through = LAYOUT_FREE.has(node.op) ? throughLayout(this, inputs) : null;
        try {
            const given = entry(contextOf(this, node, through?.inputs ?? inputs, attr));
            return (Array.isArray(given) ? given : [given]).map((value) => {
                const record = value?.kind ? value : value === undefined ? undefined : { "kind": "tensor", "tensor": value };
                if (!through || record?.kind !== "tensor" || record.perm || record.view) {
                    return record;
                }
                return through.view ? { ...record, "view": through.view } : { ...record, "perm": through.perm };
            });
        } catch (error) {
            // An error of the op builder, of a form of the node its entry does not know, with the
            // node's name.
            throw error.message?.startsWith("Importing ONNX") ? error : cannotImport(node, `cannot be read as our ops: ${String(error.message).replace(/\.$/, "")}`, error);
        } finally {
            this.graph.scope = null;
        }
    }
}

// The value of a Constant node, from whichever attribute holds it.
function constantOfAttributes(node, attr) {
    if (attr("value", null) !== null) {
        return attr("value");
    }
    const lists = { "value_float": "float32", "value_floats": "float32", "value_int": "int64", "value_ints": "int64" };
    const found = Object.keys(lists).find((name) => attr(name, null) !== null);
    if (found === undefined) {
        throw cannotImport(node, "holds a constant of a kind not read (a sparse tensor or strings)");
    }
    const value = attr(found);
    return Array.isArray(value) ? constantOf(value, [value.length], lists[found]) : constantOf([value], [], lists[found]);
}

/**
 * What an entry of the table translates a node with: its inputs as values of the graph or known
 * numbers, its attributes, the builder, and the pass.
 */
function contextOf(pass, node, inputs, attr) {
    const ctx = {
        node, attr, "ops": pass.ops, "opset": pass.opset, "training": pass.training, "fixedBatch": pass.fixedBatch,
        "graph": pass.graph,
        "count": inputs.length,
        "has": (index) => inputs[index] !== null && inputs[index] !== undefined,
        "record": (index) => inputs[index],
        "tensor": (index) => pass.tensor(inputs[index]),
        "fail": (what) => cannotImport(node, what),
        "uses": (name) => pass.uses.get(name) ?? 0,
        "transpose": (x, permutation) => pass.transpose(x, permutation),
        // An input as { tensor, perm }: the value as the graph has it, and the permutation that
        // gives the file's layout (null where it is that already).
        "layout": (index) => {
            const record = inputs[index];
            return record.kind === "tensor" && record.perm ? { "tensor": record.tensor, "perm": record.perm } : { "tensor": pass.tensor(record), "perm": null };
        },
        // A result whose file layout is `tensor` transposed by `perm` (none where null).
        "permuted": (tensor, perm) => (perm ? { "kind": "tensor", tensor, perm } : tensor),
        // An image input channels last, where the file has it channels first.
        "channelsLast": (index) => {
            const record = inputs[index];
            const rank = fileShape(record).length;
            const perm = record.kind === "tensor" ? record.perm : null;
            return perm && perm.every((axis, at) => axis === toFirst(rank)[at]) ? record.tensor : pass.transpose(pass.tensor(record), toLast(rank));
        },
        "batchSize": () => pass.batchSize(),
        // The numbers of an input that must be known at import (a shape, axes, sizes).
        "known": (index, what) => {
            const record = inputs[index];
            if (record?.kind === "constant") {
                return record.values;
            }
            if (record?.kind === "weight" && record.values !== null) {
                return Array.from(record.values);
            }
            throw cannotImport(node, `needs its ${what} known when the model is imported, and it is computed from the model's inputs`);
        },
        // An initializer laid out by `permutation` of its axes (a kernel to ours; null: as it is)
        // as a variable, an integer one too (codes); any other value transposed.
        "laidOut": (index, permutation, options) => {
            const record = inputs[index];
            const name = record.kind === "weight" ? record.name : record.initializer;
            if (name !== undefined) {
                const own = record.permutation ?? identity((record.dims ?? record.shape).length);
                return pass.weights.read(pass.ops, name, permutation === null ? own : composed(own, permutation), options);
            }
            const tensor = pass.tensor(record);
            return permutation === null ? tensor : pass.transpose(tensor, permutation);
        }
    };
    return ctx;
}
