// Applying a precision plan to a model's saved form ({ graph, model }, saveParts() in
// model/build/saved.js), as "Applying a plan" in docs/plans/done/2026-12-01-precision-optimization.md
// describes: a planned weight gets its dtype (and a master where it needs one), and every read of
// it in the training and inference passes a cast to it (a fakeQuantize to a scaled weight's
// codes, core/dtype/scaled.js); a model whose weights first get masters gets a master pass, a copy
// of the inference pass whose reads are not cast; and each output of a planned layer gets a cast
// in the layer's scope, which every use of it from another scope, and the model outputs, read
// instead. A plan rounds values; it does not change how an op calculates, but for the matrix
// products, convolutions and attention of a layer whose outputs it makes float16 or bfloat16,
// which calculate in that dtype, as PyTorch's autocast has them (decision 6 of
// docs/plans/done/2026-12-16-faster-than-pytorch.md): their float operands are cast to it (rounded,
// where they are wider) and their results are of it (the GPUs sum in float32, the CPU in float64,
// and round once), forward and so backward, where the matrix units take them (the convolutions
// since they have kernels on them: without, ResNet-50's training step of bfloat16 took 52.4 ms of
// GPU on "vulkan" where it took 48.7 in float32 arithmetic). So the graph is built again node by
// node, and every other node keeps the dtype it gave: an input of a new dtype is passed as it is
// where the op gives the same dtype with it (a product of a float16 input and float32 weights reads
// the 16-bit values), and cast back to the dtype it had, after the rounding, where the op would
// calculate in another dtype or does not take it (the layer chose its dtypes when it was built:
// normalize takes one for all). A plan replaces an earlier one for the layers it names: the
// earlier one's casts (earlier.js) are left out, and a product of such a layer calculates in the
// dtype its operands now have. Positions in the model description follow the nodes.

import { getDType, isScaledWeight } from "../core/dtype/index.js";
import { Graph } from "../core/graph/graph.js";
import { deserializeGraph, serializeGraph } from "../core/graph/serialize.js";
import { getOp } from "../ops/registry.js";
import { earlierCasts } from "./earlier.js";
import { masterFor } from "./plan.js";
import { moveDescription } from "../model/build/saved.js";
import { ancestorsOf, rootsOf, tensorsOf } from "./tensors.js";

// The ops that calculate in a layer's 16-bit float outputs' dtype (see the file's comment), with
// the positions of the operands they take in it (attention's mask stays bools); and those dtypes.
const PRODUCTS = new Map([["matmul", [0, 1]], ["conv2d", [0, 1]], ["conv2dTranspose", [0, 1]], ["attention", [0, 1, 2]]]);
const HALVES = new Set(["float16", "bfloat16"]);
// The ops of a recurrent layer's whole sequence, whose state's products are its matrix products:
// they calculate in the dtype by their attribute `productDType`, as the products of the layer
// unrolled did (ops/definitions/composite/recurrent.js), their values staying in their own: of
// values of 16 bits, only in that dtype (the op's rule).
const SEQUENCES = new Set(["lstm", "gru"]);

// The saved form with a master pass added: the nodes of the inference pass copied (but the graph
// inputs, which every pass shares) after the others, and the description's master entries.
function withMasterPass({ graph: data, model }) {
    const nodes = [...data.nodes];
    const copies = new Map();
    for (const index of [...ancestorsOf(data.nodes, rootsOf(model, "inference"))].sort((a, b) => a - b)) {
        const node = data.nodes[index];
        if (node.op === "input") {
            copies.set(index, index);
        } else {
            nodes.push({ ...node, "inputs": node.inputs.map(([source, output]) => [copies.get(source), output]) });
            copies.set(index, nodes.length - 1);
        }
    }
    const value = ([node, output]) => [copies.get(node), output];
    return {
        "graph": { ...data, nodes },
        "model": {
            ...model,
            "outputs": { ...model.outputs, "master": model.outputs.inference.map(value) },
            ...(model.predictions === undefined ? {} : { "predictions": { ...model.predictions, "master": model.predictions.inference.map((ref) => (ref === null ? null : value(ref))) } }),
            "losses": model.losses.map((loss) => ({ ...loss, "master": value(loss.inference) })),
            "metrics": { ...model.metrics, "updates": { ...model.metrics.updates, "master": model.metrics.updates.inference.map((node) => copies.get(node)) } }
        }
    };
}

// The variables with the plan's dtypes and the masters they need.
function plannedVariables(variables, plan) {
    return variables.map((variable) => {
        const dtype = plan.weights.get(variable.name);
        return dtype === undefined ? variable : { ...variable, dtype, "masterDType": masterFor(dtype, variable.masterDType) };
    });
}

// The dtypes a node of the graph `graph` gives with inputs of `dtypes`, or null if it does not
// take them.
function outputDTypes(node, dtypes, graph) {
    try {
        const op = getOp(node.op, node.version);
        const result = op.dtype(dtypes, node.attrs, graph);
        return (op.outputs.length === 1 ? [result] : result).map((dtype) => getDType(dtype).name);
    } catch {
        return null;
    }
}

// The planned layers' outputs: node position -> [[output, dtype]], leaving out those of the
// planned dtype already.
function plannedOutputs(layers, plan) {
    const planned = new Map();
    for (const [layer, dtype] of plan.activations) {
        for (const { ref, "dtype": current } of layers.get(layer) ?? []) {
            if (current !== dtype) {
                planned.set(ref[0], [...(planned.get(ref[0]) ?? []), [ref[1], dtype]]);
            }
        }
    }
    return planned;
}

/**
 * The saved form `saved` with the checked plan `plan` (checkPlan()) applied. Returns
 * { graph, model }.
 */
export function applyPlan(saved, plan) {
    const variables = plannedVariables(saved.graph.variables, plan);
    const firstMasters = saved.model.outputs.master === null && variables.some((variable) => variable.masterDType !== variable.dtype);
    const base = firstMasters ? withMasterPass(saved) : saved;
    const { model } = base;
    const original = deserializeGraph(base.graph);
    const planned = plannedOutputs(tensorsOf(base, original).layers, plan);
    // Reads of the master pass only, which read masters as they are.
    const others = ancestorsOf(base.graph.nodes, [...rootsOf(model, "training"), ...rootsOf(model, "inference")]);
    const masterOnly = model.outputs.master === null ? new Set() : new Set([...ancestorsOf(base.graph.nodes, rootsOf(model, "master"))].filter((index) => !others.has(index)));
    // The layers whose products calculate in 16 bits: layer -> dtype.
    const halves = new Map([...plan.activations].filter(([, dtype]) => HALVES.has(dtype)));
    const plannedRead = (node) => (node.op === "read" && plan.weights.has(node.attrs.variable) && !masterOnly.has(node.id) ? node.attrs.variable : undefined);

    const graph = new Graph();
    for (const { name, shape, dtype, masterDType, trainable, frozen = false } of variables) {
        graph.addVariable(name, shape, { dtype, masterDType, trainable, frozen });
    }
    const add = (op, inputs, attrs, version, scope) => {
        graph.scope = scope;
        return graph.addNode(op, inputs, attrs, version);
    };
    const cast = (value, dtype, scope) => add("cast", [value], { dtype }, undefined, scope)[0];
    // What follows a read of a weight with a master: a cast to its dtype, or a scaled weight's
    // fakeQuantize.
    const round = (value, weight, scope) => {
        const variable = graph.getVariable(weight);
        return isScaledWeight(variable) ? add("fakeQuantize", [value], { "dtype": variable.dtype }, undefined, scope)[0] : cast(value, variable.dtype, scope);
    };
    // Original node -> its new node; original value -> its new value; and what uses from other
    // scopes read instead.
    const nodes = new Map();
    const own = new Map();
    const outside = new Map();
    const earlier = earlierCasts(original, plan, {
        "products": PRODUCTS, "halves": HALVES, planned,
        "rounds": (node) => node.inputs[0].node.op === "read" && graph.getVariable(node.inputs[0].node.attrs.variable).dtype === node.outputs[0].dtype
    });
    const valueFor = (value, scope) => (value.node.scope !== scope ? outside.get(value) : undefined) ?? own.get(value);
    for (const node of original.nodes) {
        const { scope } = node;
        const weight = node.op === "cast" || node.op === "fakeQuantize" ? plannedRead(node.inputs[0].node) : undefined;
        if (weight !== undefined && original.getVariable(weight).dtype === node.attrs.dtype) {
            // The rounding after a read of a narrow or scaled weight: to the planned dtype, or none.
            const { dtype, masterDType } = graph.getVariable(weight);
            const read = own.get(node.inputs[0]);
            own.set(node.outputs[0], dtype === masterDType ? read : round(read, weight, scope));
            continue;
        }
        if (earlier.operands.has(node)) {
            own.set(node.outputs[0], valueFor(node.inputs[0], scope));
            continue;
        }
        if (earlier.outputs.has(node)) {
            const [[, dtype]] = planned.get(node.id);
            const inner = own.get(node.inputs[0]);
            const made = inner.dtype === dtype ? inner : cast(inner, dtype, scope);
            own.set(node.outputs[0], made);
            outside.set(node.outputs[0], made);
            continue;
        }
        let inputs = node.inputs.map((input) => valueFor(input, scope));
        const renamed = plan.activations.has(scope) && !masterOnly.has(node.id);
        const half = PRODUCTS.has(node.op) && !masterOnly.has(node.id) ? halves.get(scope) : undefined;
        const operands = PRODUCTS.get(node.op);
        if (half !== undefined && operands.every((position) => getDType(inputs[position].dtype).kind === "float")) {
            inputs = inputs.map((input, position) => (input.dtype === half || !operands.includes(position) ? input : cast(input, half, scope)));
        } else if (inputs.some((input, index) => input.dtype !== node.inputs[index].dtype)) {
            const given = outputDTypes(node, inputs.map((input) => input.dtype), graph);
            // A product of a layer the plan names calculates in what its operands are now.
            const free = renamed && PRODUCTS.has(node.op) && given !== null;
            if (!free && (given === null || given.some((dtype, index) => dtype !== node.outputs[index].dtype))) {
                inputs = inputs.map((input, index) => (input.dtype === node.inputs[index].dtype ? input : cast(input, node.inputs[index].dtype, scope)));
            }
        }
        const values = inputs[0]?.dtype;
        const sequenceHalf = SEQUENCES.has(node.op) && !masterOnly.has(node.id) && !(HALVES.has(values) && values !== halves.get(scope)) ? halves.get(scope) : undefined;
        // A sequence of a layer the plan names calculates in the plan's dtype, or in its values'.
        const attrs = sequenceHalf !== undefined || (SEQUENCES.has(node.op) && renamed) ? { ...node.attrs, "productDType": sequenceHalf ?? null } : node.attrs;
        const outputs = add(node.op, inputs, attrs, node.version, scope);
        // An assignment has no outputs: it is the node added last.
        nodes.set(node, graph.nodes.at(-1));
        node.outputs.forEach((output, index) => own.set(output, outputs[index]));
        const read = plannedRead(node);
        if (read !== undefined && original.getVariable(read).dtype === original.getVariable(read).masterDType && graph.getVariable(read).dtype !== graph.getVariable(read).masterDType) {
            // A weight that had no master has no rounding after its reads: it gets one.
            own.set(node.outputs[0], round(outputs[0], read, scope));
        }
        for (const [index, dtype] of planned.get(node.id) ?? []) {
            const made = own.get(node.outputs[index]);
            outside.set(node.outputs[index], made.dtype === dtype ? made : cast(made, dtype, scope));
        }
    }
    graph.scope = null;

    // Model outputs read the casts; everything else follows its node.
    const ref = (map) => ([index, output]) => {
        const value = map(original.nodes[index].outputs[output]);
        return [value.node.id, value.index];
    };
    const output = ref((value) => outside.get(value) ?? own.get(value));
    const value = ref((found) => own.get(found));
    const position = (index) => nodes.get(original.nodes[index]).id;
    return { "graph": serializeGraph(graph), "model": moveDescription(model, { value, position, output }) };
}
