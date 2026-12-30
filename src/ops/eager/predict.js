// ops.predict(model, inputs, options) of a Computation's call()
// (docs/plans/done/2026-12-30-models-in-computations.md): a model's prediction pass, copied node by node
// into the call's graph with the batch made concrete, its inputs the values given, its weights
// variables of the call's graph under names of its own ("<place>/<name>", "<place>:average/<name>"
// for options.weights "average"), which the step reads from the model's store (models.js
// storesOf()). It gives what predict() gives: the first output for one value, every output for an
// array.

import { SymbolicTensor } from "../../core/graph/graph.js";
import { formatShape, resolveShape } from "../../core/graph/shape.js";
import { requireOptions } from "../../core/options.js";
import { getOp } from "../registry.js";
import { describeArgument } from "./signature.js";

/**
 * What the ops.predict() calls of one call() made, for its step: `reads`, prefix -> { side, weights,
 * prefix } per model and choice of weights read; `feeds`, the inputs it made, [{ name, side }], each
 * fed the model's training step count; `variables`, the names of the variables it declared.
 */
export function predictions() {
    return { "reads": new Map(), "feeds": [], "variables": new Set(), "values": new Map(), "randoms": new Map() };
}

/** The op builder of a Computation's call(): `ops`, with predict() for the models of `sides`. */
export function withPredict(graph, ops, sides, record) {
    return Object.freeze({ ...ops, "predict": (model, inputs, options) => predictOf(graph, sides, record, model, inputs, options) });
}

function predictOf(graph, sides, record, model, given, options = {}) {
    const place = sides.findIndex((side) => side.model === model);
    if (place === -1) {
        throw new TypeError(sides.length === 0
            ? "ops.predict() runs a model that the Computation names in its option \"models\": new gw.ops.Computation({ \"models\": [model], call })."
            : "ops.predict(): this model is not one of the Computation's \"models\": a Computation names every model that its call() runs.");
    }
    const { weights = "declared" } = requireOptions(options, ["weights"], "The options of ops.predict()");
    const side = sides[place];
    const pass = side.pass(weights);
    const values = inputsOf(graph, pass, given);
    const batch = batchOf(pass, values);
    const prefix = weights === "average" ? `${place}:average/` : `${place}/`;
    if (!record.reads.has(prefix)) {
        record.reads.set(prefix, { side, weights, prefix });
    }
    // The model's values -> the call's.
    const copied = new Map();
    pass.inputs.forEach(({ input }, position) => {
        if (values[position] !== null) {
            copied.set(input, values[position]);
        }
    });
    if (pass.random !== null) {
        copied.set(pass.random, randomInput(graph, record, side, place, pass.random));
    }
    const scope = graph.scope;
    try {
        for (const node of pass.nodes) {
            graph.scope = node.scope;
            const outputs = node.op === "read"
                ? [readOf(graph, record, pass.graph, prefix, node.attrs.variable)]
                : copyNode(graph, node, node.inputs.map((value) => copied.get(value)), batch);
            node.outputs.forEach((value, index) => copied.set(value, outputs[index]));
        }
    } finally {
        graph.scope = scope;
    }
    const outputs = pass.fetches.map((fetch) => copied.get(fetch));
    return Array.isArray(given) ? outputs : outputs[0];
}

// The values given, one per model input (null where none is given), checked: predict()'s forms,
// each value of the call, of the input's shape after a batch dimension and of its dtype.
function inputsOf(graph, pass, given) {
    const { inputs } = pass;
    const label = (position) => `"${inputs[position].name}"`;
    let values;
    if (Array.isArray(given)) {
        if (given.length !== inputs.length) {
            throw new RangeError(`ops.predict(): the model has ${inputs.length} input(s), but got an array of ${given.length}. An input that its outputs do not depend on may be null.`);
        }
        values = [...given];
    } else {
        const wanted = inputs.length === 1 ? [0] : inputs.flatMap((input, position) => (input.needed ? [position] : []));
        if (wanted.length !== 1) {
            throw new RangeError(`ops.predict(): the model's outputs depend on the inputs ${wanted.map(label).join(", ")}: give them as an array, a value or null per model input.`);
        }
        values = inputs.map((_, position) => (position === wanted[0] ? given : null));
    }
    values.forEach((value, position) => {
        const { input, needed } = inputs[position];
        if (value === null || value === undefined) {
            if (needed) {
                throw new TypeError(`ops.predict(): model input ${label(position)} (position ${position}) is ${String(value)}, but the outputs depend on it.`);
            }
            values[position] = null;
            return;
        }
        if (!(value instanceof SymbolicTensor) || value.graph !== graph) {
            throw new TypeError(`ops.predict(): model input ${label(position)} is ${value instanceof SymbolicTensor ? "a value of another graph" : describeArgument(value)}, but it must be a value of this call.`);
        }
        const expected = input.shape.slice(1);
        if (value.shape.length !== input.shape.length || value.shape.slice(1).some((dimension, axis) => dimension !== expected[axis])) {
            throw new RangeError(`ops.predict(): model input ${label(position)} takes values of shape [batch${expected.map((dimension) => `, ${dimension}`).join("")}], but got ${formatShape(value.shape)}.`);
        }
        if (value.dtype !== input.dtype) {
            throw new TypeError(`ops.predict(): model input ${label(position)} takes "${input.dtype}", but got "${value.dtype}": ops.cast() converts a value.`);
        }
    });
    return values;
}

// The batch size of the values given: their first dimension, the same for each.
function batchOf(pass, values) {
    const sizes = values.flatMap((value) => (value === null ? [] : [value.shape[0]]));
    if (sizes.length === 0) {
        throw new TypeError("ops.predict() needs a value for at least one model input, whose first dimension is the batch.");
    }
    const differs = sizes.find((size) => size !== sizes[0]);
    if (differs !== undefined) {
        throw new RangeError(`ops.predict(): the values given have batches of ${sizes[0]} and ${differs}: each model input takes the same batch.`);
    }
    if (sizes[0] < 1) {
        throw new RangeError("ops.predict(): the batch, the values' first dimension, must hold at least one sample.");
    }
    return sizes[0];
}

// A node of the model's pass added to the call's graph, on `inputs`, its shapes concrete at `batch`.
function copyNode(graph, node, inputs, batch) {
    const op = getOp(node.op, node.version);
    const attrs = { ...node.attrs };
    for (const [name, spec] of Object.entries(op.attrs)) {
        if (spec.type === "shape" && Array.isArray(attrs[name])) {
            attrs[name] = resolveShape(attrs[name], batch);
        }
    }
    const add = () => graph.addNode(node.op, inputs, attrs, node.version);
    return node.recomputed ? graph.recompute(add) : add();
}

// The value of variable `name` of the model's graph, read in the call's: declared there once per
// prefix, read once.
function readOf(graph, record, modelGraph, prefix, name) {
    const named = `${prefix}${name}`;
    if (!record.values.has(named)) {
        const variable = modelGraph.getVariable(name);
        graph.addVariable(named, variable.shape, { "dtype": variable.dtype, "masterDType": variable.masterDType, "trainable": variable.trainable });
        record.variables.add(named);
        record.values.set(named, graph.addNode("read", [], { "variable": named })[0]);
    }
    return record.values.get(named);
}

// The input of the step that a model's pass drawing random numbers reads its step count from, made once per model.
function randomInput(graph, record, side, place, random) {
    if (!record.randoms.has(place)) {
        const name = `model${place}:random:step`;
        record.randoms.set(place, graph.addNode("input", [], { name, "shape": [...random.shape], "dtype": random.dtype })[0]);
        record.feeds.push({ name, side });
    }
    return record.randoms.get(place);
}
