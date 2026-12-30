// What the model ops of one call of a Computation (predict.js, weights.js, loss.js, update.js;
// docs/plans/done/2026-12-30-models-in-computations.md, docs/plans/done/2026-12-30-training-loops-over-models.md)
// make, for the call's step (step.js): the variables that the call's graph declares for its models
// ("<place>/<name>", "<place>:average/<name>": place, the model's in `models`), their reads and
// writes, the training passes so far, and the inputs that each run feeds (a model's count of
// training steps, its learning rate).

/** A new call's record. */
export function callRecord() {
    return {
        // prefix -> { side, weights, prefix }: per model and choice of weights, the store's view
        // that the step reads under that prefix (models.js storesOf()).
        "reads": new Map(),
        // [{ name, side, place, kind }]: the inputs made, fed at each run: "random", the model's
        // count of training steps; "rate", the learning rate of its update.
        "feeds": [],
        // "<kind>:<place>" -> the value of that input (feedInput()).
        "inputs": new Map(),
        // The names of the variables declared.
        "variables": new Set(),
        // name -> the value of its one read (cachedRead()).
        "values": new Map(),
        // value -> the name of the weight it is the value of (ops.weights(), weights.js).
        "weights": new Map(),
        // place -> the training passes of that model so far: [{ outputs, copied, extras, batch, prefix }].
        "trainings": new Map(),
        // name -> the value that the training passes assign it, the last one's.
        "pending": new Map(),
        // The "assign" nodes of the call: ops.update()'s, then the training passes' (finishCall()).
        "assigns": [],
        // place -> the side of each model that ops.update() updates.
        "updates": new Map()
    };
}

/**
 * The place of `model` among the Computation's models (`sides`), for `what` ("ops.predict()" ...).
 * Throws where it is none of them.
 */
export function placeOf(sides, model, what) {
    const place = sides.findIndex((side) => side.model === model);
    if (place === -1) {
        throw new TypeError(sides.length === 0
            ? `${what} works on a model that the Computation names in its option "models": new gw.ops.Computation({ "models": [model], call }).`
            : `${what}: this model is not one of the Computation's "models": a Computation names every model that its call() runs.`);
    }
    return place;
}

/**
 * The prefix of the variables of the model in `place` (`side`) for a choice of weights:
 * "<place>/", or "<place>:average/" for "average"; the step reads that view of its store.
 */
export function prefixOf(record, side, place, weights = "declared") {
    const prefix = weights === "average" ? `${place}:average/` : `${place}/`;
    if (!record.reads.has(prefix)) {
        record.reads.set(prefix, { side, weights, prefix });
    }
    return prefix;
}

/** Declares a model's `variable` in the call's graph under `prefix`, once: its name there. */
export function declare(graph, record, prefix, variable) {
    const named = `${prefix}${variable.name}`;
    if (!record.variables.has(named)) {
        graph.addVariable(named, variable.shape, { "dtype": variable.dtype, "masterDType": variable.masterDType, "trainable": variable.trainable });
        record.variables.add(named);
    }
    return named;
}

/** The value of a model's `variable` read in the call's graph: declared there once per prefix, read once. */
export function cachedRead(graph, record, prefix, variable) {
    const named = declare(graph, record, prefix, variable);
    if (!record.values.has(named)) {
        record.values.set(named, graph.addNode("read", [], { "variable": named })[0]);
    }
    return record.values.get(named);
}

/**
 * The input of the step that is fed `kind` of the model in `place` at each run, made once:
 * "random", the count of training steps that a pass drawing random numbers reads, as predict() and
 * fit() feed it (of `like`'s shape and dtype, the model's input); "rate", the learning rate of its
 * update, a float64 scalar, as fit() feeds its own.
 */
export function feedInput(graph, record, side, place, kind, like = null) {
    const key = `${kind}:${place}`;
    if (!record.inputs.has(key)) {
        const name = kind === "random" ? `model${place}:random:step` : `model${place}:learningRate`;
        const [shape, dtype] = kind === "random" ? [[...like.shape], like.dtype] : [[], "float64"];
        record.inputs.set(key, graph.addNode("input", [], { name, shape, dtype })[0]);
        record.feeds.push({ name, side, place, kind });
    }
    return record.inputs.get(key);
}
