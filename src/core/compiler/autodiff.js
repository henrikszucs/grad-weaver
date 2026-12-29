// Automatic differentiation on the graph (reverse mode).
// Each op defines its gradient as a function that emits more ops, so the backward pass is
// itself part of the graph and runs on whatever backend the graph runs on.
// See "Automatic differentiation" in docs/plans/2026-11-27-core-architecture.md.

import { getDType } from "../dtype/index.js";
import { normalizeAxis } from "../graph/shape.js";
import { getOp } from "../../ops/registry.js";

// A node of a backward pass -> the node whose gradient it helps to calculate.
const origins = new WeakMap();

/**
 * The node that a node of a backward pass was emitted for, or undefined for every other node: where
 * it belongs when a model is cut into sections (model/distribution/sections/). Kept beside the
 * graph, so that it is no part of what is saved or hashed.
 */
export function originOf(node) {
    return origins.get(node);
}

const isFloat = (tensor) => getDType(tensor.dtype).kind === "float";

/**
 * The dtype a tensor's gradient is kept in. A gradient is not a value of the tensor, so for a
 * narrow (packed) dtype it must not be rounded to the few values that dtype can hold; it is
 * kept in the native float the dtype widens to.
 */
export function gradientDType(tensor) {
    const dtype = getDType(tensor.dtype);
    return dtype.packed ? dtype.widen : dtype.name;
}

/**
 * Emits the ops that compute the gradient of `target` with respect to each of `sources`.
 * - target:  a scalar float value of the graph (a loss)
 * - sources: values of the graph (for a variable: the result of ops.read)
 * Returns one gradient per source, with the source's shape and dtype (for a narrow dtype:
 * the native float it widens to), or null if the target does not depend on that source
 * through differentiable ops.
 */
export function gradients(graph, ops, target, sources) {
    if (target.shape.length !== 0 || !isFloat(target)) {
        throw new TypeError("Gradients are taken of a scalar float value, such as a loss.");
    }
    // Nodes that exist now. The gradient ops added below are not walked.
    const nodes = graph.nodes.slice(0, target.node.id + 1);

    // The values that depend on a source. Only these need a gradient: the rest of the graph
    // (work on input data, say) is not differentiated, so it costs nothing and cannot fail.
    const relevant = markRelevant(nodes, new Set(sources));

    // Value -> the sum of the gradients that have arrived for it so far. The first one is the
    // gradient of the target with respect to itself, in the dtype gradients are kept in.
    const arrived = new Map();
    arrived.set(target, ops.constant(1, [], gradientDType(target)));
    backward(graph, ops, nodes, relevant, arrived);
    return sources.map((source) => arrived.get(source) ?? null);
}

/**
 * The gradients of `sources` through the nodes added to `graph` from index `start` on, from
 * `seeds` ([[value, gradient]], of values those nodes made): what the decomposition of a composite
 * op's gradient takes where it differentiates arithmetic it emits itself, and wants the gradients
 * of values made inside it besides its inputs' (a GRU's state part of every gate,
 * ops/definitions/composite/recurrent-grad.js). null for a source no gradient reaches.
 */
export function gradientsThrough(graph, ops, start, seeds, sources) {
    const emitted = graph.nodes.slice(start);
    const arrived = new Map(seeds);
    backward(graph, ops, emitted, markRelevant(emitted, new Set(sources)), arrived);
    return sources.map((source) => arrived.get(source) ?? null);
}

// Adds to `relevant` the outputs of the nodes that use a relevant value, and returns it.
function markRelevant(nodes, relevant) {
    for (const node of nodes) {
        if (node.inputs.some((input) => relevant.has(input))) {
            node.outputs.forEach((output) => relevant.add(output));
        }
    }
    return relevant;
}

/**
 * The values of `nodes` whose gradients through slices are joined: value -> axis, for each value
 * of which two or more slices are taken along one axis, without overlapping. The gradient of a
 * slice is the value's shape, zeros but where the slice took its part; so the sum of several is
 * a concat of their gradients, with zeros where no slice took values. Summed, it would cost one
 * whole value per slice: an unrolled recurrent layer takes a slice of one value for each of its
 * steps, which would cost steps² work.
 */
function joinableSlices(nodes, relevant) {
    const slicesOf = new Map();
    for (const node of nodes) {
        const [value] = node.inputs;
        if (node.op === "slice" && relevant.has(value) && isFloat(value)) {
            slicesOf.set(value, [...(slicesOf.get(value) ?? []), node]);
        }
    }
    const joinable = new Map();
    for (const [value, slices] of slicesOf) {
        const axes = new Set(slices.map((node) => normalizeAxis(node.attrs.axis, value.shape.length)));
        const ranges = slices.map(({ attrs }) => [attrs.start, attrs.start + attrs.size]).sort((a, b) => a[0] - b[0]);
        if (slices.length > 1 && axes.size === 1 && ranges.every(([start], index) => index === 0 || start >= ranges[index - 1][1])) {
            joinable.set(value, [...axes][0]);
        }
    }
    return joinable;
}

// Adds `gradient` to what has arrived for `input`, in the dtype its gradient is kept in.
function addGradient(ops, arrived, input, gradient) {
    const kept = gradient.dtype === gradientDType(input) ? gradient : ops.cast(gradient, gradientDType(input));
    const previous = arrived.get(input);
    arrived.set(input, previous ? ops.add(previous, kept) : kept);
}

// Walks `nodes` backwards and adds the gradients of their inputs to `arrived`. By the time a
// node is reached, every node that uses its outputs has been visited, so the gradients of its
// outputs are complete. The gradients of joinable slices (joinableSlices()) wait until their
// value's node is reached, or the walk ends, and are joined then.
function backward(graph, ops, nodes, relevant, arrived) {
    const joinable = joinableSlices(nodes, relevant);
    // Value -> the gradients of its joinable slices so far: [{ start, gradient }].
    const waiting = new Map();
    const join = (value) => {
        const pieces = waiting.get(value);
        if (!pieces) {
            return;
        }
        waiting.delete(value);
        const axis = joinable.get(value);
        const zeros = (count) => {
            const shape = [...value.shape];
            shape[axis] = count;
            return ops.broadcastTo(ops.constant(0, [], gradientDType(value)), shape);
        };
        const parts = [];
        let end = 0;
        for (const { start, gradient } of pieces.sort((a, b) => a.start - b.start)) {
            // An empty slice gives nothing, and may start where the slice before it has not ended.
            if (gradient.shape[axis] === 0) {
                continue;
            }
            if (start > end) {
                parts.push(zeros(start - end));
            }
            parts.push(gradient);
            end = start + gradient.shape[axis];
        }
        if (end < value.shape[axis]) {
            parts.push(zeros(value.shape[axis] - end));
        }
        // Slices of an axis without elements leave nothing to join.
        addGradient(ops, arrived, value, parts.length === 0 ? zeros(0) : parts.length === 1 ? parts[0] : ops.concat(parts, axis));
    };
    // Adds the gradients of one node's inputs.
    const visit = (node) => {
        node.outputs.forEach(join);
        const outputGradients = node.outputs.map((output) => arrived.get(output) ?? null);
        if (outputGradients.every((gradient) => gradient === null)) {
            return;
        }
        if (!node.inputs.some((input) => relevant.has(input))) {
            return;   // a leaf (input, constant or read), or nothing here depends on a source
        }
        const [value] = node.inputs;
        if (node.op === "slice" && joinable.has(value)) {
            const gradient = outputGradients[0];
            const kept = gradient.dtype === gradientDType(value) ? gradient : ops.cast(gradient, gradientDType(value));
            waiting.set(value, [...(waiting.get(value) ?? []), { "start": node.attrs.start, "gradient": kept }]);
            return;
        }
        const inputGradients = inputGradientsOf(graph, ops, node, outputGradients, relevant);
        node.inputs.forEach((input, index) => {
            const gradient = inputGradients[index];
            // Gradients only exist for real-valued tensors.
            if (gradient !== null && gradient !== undefined && isFloat(input) && relevant.has(input)) {
                addGradient(ops, arrived, input, gradient);
            }
        });
    };
    for (let i = nodes.length - 1; i >= 0; i--) {
        const node = nodes[i];
        const start = graph.nodes.length;
        visit(node);
        // Nodes emitted for a node of its decomposition (inputGradientsOf()) are the node's too.
        graph.nodes.slice(start).forEach((emitted) => origins.set(emitted, node));
    }
    [...waiting.keys()].forEach(join);
}

// The gradients of a node's inputs: from its op's gradient rule or, for a composite op without
// one (or whose rule declines, returning null), through its decomposition, which is emitted again
// for the backward pass (the forward pass keeps the op itself) and differentiated like the rest of
// the graph.
function inputGradientsOf(graph, ops, node, outputGradients, relevant) {
    const op = getOp(node.op, node.version);
    // The op's own arithmetic: its numbers next to bfloat16 are float32 (Graph's opArithmetic).
    const gradients = op.grad ? graph.asOpArithmetic(() => op.grad(ops, node.inputs, node.outputs, outputGradients, node.attrs)) : null;
    if (gradients !== null) {
        return gradients;
    }
    if (!op.decompose) {
        throw new Error(`Op "${op.name}" has no gradient, but a gradient was requested through it.`);
    }
    return decompositionGradients(graph, ops, node, outputGradients, relevant);
}

/**
 * The gradients of a composite op's inputs through its decomposition, emitted again and
 * differentiated, whatever its gradient rule says: what autodiff takes for a composite op without
 * one, and the decomposition of an op of a composite's gradient that keeps that arithmetic
 * (maxPoolGrad). `node`: { op, version, inputs, attrs }; `relevant`: the inputs that need theirs.
 */
export function decompositionGradients(graph, ops, node, outputGradients, relevant) {
    const op = getOp(node.op, node.version);
    const start = graph.nodes.length;
    // An element-wise op's values are worked out again where its gradient needs them, not kept
    // from the forward pass: its copy is no work of the forward pass's (buildProgram() keeps it
    // apart), so it joins the backward pass's element-wise kernel (GELU's: GPT-2's forward kernel
    // wrote five float32 values of [4096, 3072] for it, 0.36 ms where its result takes 0.09).
    const recomputing = graph.recomputing;
    graph.recomputing = recomputing || op.elementwise;
    let produced;
    try {
        produced = graph.asOpArithmetic(() => op.decompose(ops, node.inputs, node.attrs));
    } finally {
        graph.recomputing = recomputing;
    }
    const results = Array.isArray(produced) ? produced : [produced];
    const emitted = graph.nodes.slice(start);
    const arrived = new Map();
    results.forEach((result, index) => {
        if (outputGradients[index]) {
            arrived.set(result, outputGradients[index]);
        }
    });
    backward(graph, ops, emitted, markRelevant(emitted, new Set(node.inputs.filter((input) => relevant.has(input)))), arrived);
    // What arrived for an input is its whole gradient, over every position it is given at (a
    // self-attention's query, key and value): it counts once, at the first of them.
    return node.inputs.map((input, position) => (node.inputs.indexOf(input) === position ? arrived.get(input) ?? null : null));
}
