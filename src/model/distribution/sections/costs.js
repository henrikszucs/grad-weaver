// What each layer of a model costs, for deciding where to cut it (partition.js): its work, the
// variables it keeps, the values it holds between the passes, and the bytes that would travel if
// the model were cut behind it. Every layer is taken as a section of its own (place.js), so that
// the backward pass, the optimizer's work and its state count where they would run. The work is an
// estimate, in multiply-adds; the memory is one too, which the plans of the compiled sections
// correct (sections.js).

import { originOf } from "../../../core/compiler/autodiff.js";
import { resolveShape, sizeOf } from "../../../core/graph/shape.js";
import { neededNodes } from "../../../core/runtime/step.js";
import { ANYWHERE, bytesOfValue, placeNodes } from "./place.js";

// The products whose last dimension of the first operand is summed over.
const PRODUCTS = ["matmul", "dense", "quantizedMatmul"];
// Ops that move no values, or none that count beside the others.
const FREE = ["reshape", "read", "assign", "input", "constant", "broadcastTo", "stopGradient", "dim"];

// The multiply-adds of a node, about, for a batch size: of products, convolutions and attention
// from their shapes, of every other op one for each element it reads or writes.
function workOf(node, batch) {
    const shapes = node.inputs.map((input) => resolveShape(input.shape, batch));
    const sizes = shapes.map(sizeOf);
    const [output] = node.outputs.map((value) => resolveShape(value.shape, batch));
    if (FREE.includes(node.op)) {
        return 0;
    }
    if (PRODUCTS.includes(node.op)) {
        return sizeOf(output) * (shapes[0].at(-1) ?? 1);
    }
    if (node.op === "matmulTransposed") {
        const { axesA } = node.attrs;
        return sizeOf(output) * shapes[0][axesA === null ? shapes[0].length - 1 : axesA.at(-1)];
    }
    if (/^conv\dd.*KernelGradient$/.test(node.op)) {
        return sizes[1] * sizeOf(output) / output.at(-1);
    }
    if (/^conv\dd/.test(node.op)) {
        // Each output (of a transposed convolution, each input) meets the kernel of its channel.
        return Math.max(sizeOf(output), sizes[0]) * sizes[1] / shapes[1].at(-1);
    }
    if (node.op.startsWith("attention")) {
        // [batch, steps, heads, size]: every step of the query with every one of the key, twice.
        return 2 * sizes[0] * shapes[1][1] * (node.op.endsWith("Grad") ? 2 : 1);
    }
    return Math.max(output === undefined ? 0 : sizeOf(output), ...sizes, 0);
}

/**
 * The costs of a model's layers (their `names`, in order) in a step, for a batch size:
 * { layers, crossing }.
 * - step:      { fetches, assigns }: the training step, or the prediction of a model without one
 * - layers:    per layer { name, work, variables, held, largest }: multiply-adds; the variables it
 *              owns; the bytes of the values kept for the backward pass, and of its gradients; and
 *              of the largest op's operands and results, its variables aside
 * - crossing:  per layer, the bytes that travel between it and the next if they are apart
 */
export function costsOf(graph, step, names, batch) {
    const { places, owners } = placeNodes(graph, new Map(names.map((name, index) => [name, index])));
    const layers = names.map((name) => ({ name, "work": 0, "variables": [], "held": 0, "largest": 0 }));
    const crossing = new Array(names.length).fill(0);
    owners.forEach((layer, name) => layers[layer].variables.push(graph.getVariable(name)));
    const needed = [...neededNodes(step.fetches, step.assigns)].sort((a, b) => a.id - b.id);
    // Value -> the nodes that use it.
    const users = new Map();
    for (const node of needed) {
        node.inputs.forEach((input) => users.set(input, [...(users.get(input) ?? []), node]));
        const layer = layers[places[node.id]];
        if (layer !== undefined) {
            layer.work += workOf(node, batch);
            // Variables count as what the layer owns.
            const operands = [...new Set([...node.inputs, ...node.outputs])].filter((value) => value.node.op !== "read");
            layer.largest = Math.max(layer.largest, operands.reduce((sum, value) => sum + bytesOfValue(value, batch), 0));
        }
    }
    for (const [value, nodes] of users) {
        const from = places[value.node.id];
        if (from === ANYWHERE) {
            continue;
        }
        const bytes = bytesOfValue(value, batch);
        // Used by the other pass than it was made in: a value the backward pass needs, or a
        // gradient the update does.
        const backward = originOf(value.node) !== undefined;
        if (value.node.op !== "read" && nodes.some((node) => (originOf(node) !== undefined) !== backward)) {
            layers[from].held += bytes;
        }
        const used = nodes.map((node) => places[node.id]).filter((place) => place !== ANYWHERE);
        for (let cut = Math.min(from, ...used); cut < Math.max(from, ...used); cut++) {
            crossing[cut] += bytes;
        }
    }
    return { layers, crossing };
}
