// ops.predict(model, inputs, options) of a Computation's call()
// (docs/plans/done/2026-12-30-models-in-computations.md): a model's prediction pass, copied node by node
// into the call's graph with the batch made concrete (core/graph/copy.js), its inputs the values given, its
// weights variables of the call's graph under names of its own ("<place>/<name>",
// "<place>:average/<name>" for options.weights "average"; record.js), which the step reads from
// the model's store (models.js storesOf()). It gives what predict() gives: the first output for one
// value, every output for an array. With { "training": true }, the training pass, as fit() runs it
// (docs/plans/done/2026-12-30-training-loops-over-models.md): dropout on, batch normalization on the
// batch's statistics, which the call assigns when its run ends.

import { copyNodes } from "../../core/graph/copy.js";
import { requireOptions } from "../../core/options.js";
import { batchOf, inputsOf } from "./copy.js";
import { cachedRead, declare, feedInput, placeOf, prefixOf } from "./record.js";

/** ops.predict() of a call: `sides`, the Computation's models; `record`, the call's (record.js). */
export function predictOf(graph, sides, record, model, given, options = {}) {
    const place = placeOf(sides, model, "ops.predict()");
    const { weights = "declared", training = false } = requireOptions(options, ["weights", "training"], "The options of ops.predict()");
    if (typeof training !== "boolean") {
        throw new TypeError("\"training\" of ops.predict() must be true or false.");
    }
    if (training && weights !== "declared") {
        throw new TypeError(`ops.predict(): the training pass calculates with the declared weights, as fit() does: "training": true takes no "weights": "${weights}".`);
    }
    const side = sides[place];
    const pass = training ? side.trainingPass() : side.pass(weights);
    const values = inputsOf(graph, pass, given, "ops.predict()");
    const batch = batchOf(values, "ops.predict()");
    const prefix = prefixOf(record, side, place, weights);
    // The model's values -> the call's.
    const copied = new Map();
    pass.inputs.forEach(({ input }, position) => {
        if (values[position] !== null) {
            copied.set(input, values[position]);
        }
    });
    if (pass.random !== null) {
        copied.set(pass.random, feedInput(graph, record, side, place, "random", pass.random));
    }
    const outputs = training
        ? trainingPass(graph, record, { place, pass, prefix, copied, batch })
        : inferencePass(graph, record, { pass, prefix, copied, batch });
    return Array.isArray(given) ? outputs : outputs[0];
}

// The prediction pass: each variable read once in the call, whatever the number of passes.
function inferencePass(graph, record, { pass, prefix, copied, batch }) {
    copyNodes(graph, pass.nodes, copied, batch, { "read": (node) => cachedRead(graph, record, prefix, pass.graph.getVariable(node.attrs.variable)) });
    return pass.fetches.map((fetch) => copied.get(fetch));
}

/**
 * The training pass, as fit()'s: each read of a trained weight a read of its own, as in the
 * model's graph, so that the gradients of its reads add up in fit()'s order (weights.js); a
 * variable that an earlier training pass of the call assigned (batch normalization's statistics)
 * read as that pass left it, so that the updates chain as a second forward pass's do in PyTorch;
 * the random streams of each pass after the first its own. Records the pass: its outputs, its
 * values, the terms its layers add to the objective (`extras`), and what it assigns.
 */
function trainingPass(graph, record, { place, pass, prefix, copied, batch }) {
    const passes = record.trainings.get(place) ?? [];
    record.trainings.set(place, passes);
    // The sums of the model's products, as its compile option `accumulate` has them (fit()'s gradients too).
    if (pass.accumulate !== null && graph.accumulate === null) {
        graph.accumulate = pass.accumulate;
    }
    const read = (node) => {
        const variable = pass.graph.getVariable(node.attrs.variable);
        const named = declare(graph, record, prefix, variable);
        if (record.pending.has(named)) {
            return record.pending.get(named);
        }
        return variable.trainable ? graph.addNode("read", [], { "variable": named })[0] : cachedRead(graph, record, prefix, variable);
    };
    copyNodes(graph, pass.nodes, copied, batch, { read, "stream": passes.length === 0 ? null : (name) => `${name}/${passes.length + 1}` });
    for (const { variable, value } of pass.assigns) {
        record.pending.set(declare(graph, record, prefix, pass.graph.getVariable(variable)), copied.get(value));
    }
    const outputs = pass.fetches.map((fetch) => copied.get(fetch));
    passes.push({ outputs, copied, "extras": pass.extras.map((extra) => copied.get(extra)), batch, prefix });
    return outputs;
}
