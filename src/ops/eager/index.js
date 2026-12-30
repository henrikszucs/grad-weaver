// gw.ops.eager and gw.ops.Computation (docs/plans/done/2026-12-28-eager-ops.md): every op of the op
// builder on tensors, each call a kept step of one op (eager.js), but the five that make a graph's
// own values, and gradients and the model ops (a Computation's, gradients.js and model-ops.js); and
// functions of the builder, compiled per signature (computation.js). The eager ops are the
// builder's methods as they are when asked for, so that an op defined later (ops.define) is one too.

import { createBuilder } from "../../core/graph/builder.js";
import { Graph } from "../../core/graph/graph.js";
import { listOps, listSeverals } from "../registry.js";
import { callEager, steps } from "./eager.js";

export { Computation } from "./computation.js";

// The builder's methods that are no eager ops, and what to use instead.
const REFUSED = {
    "input": "the inputs of an eager op are the tensors it is given",
    "constant": "a constant is a tensor: new gw.data.Tensor(values, shape)",
    "read": "variables are a model's, read by its layers",
    "assign": "variables are a model's, assigned by its optimizer",
    "dim": "a tensor's shape holds its dimensions: tensor.shape[axis]",
    "gradients": "gradients are taken in a Computation, by ops.gradients(target, sources) in its call()",
    "predict": "a model predicts with model.predict(), and in a Computation's call() with ops.predict(model, inputs), the model in its option \"models\"",
    "weights": "a model's weights are read with model.getWeights(), and in a Computation's call() with ops.weights(model)",
    "loss": "a model's loss is fit()'s, and in a Computation's call() ops.loss(model, outputs, targets)",
    "update": "a model trains with fit(), and in a Computation's call() with ops.update(model, gradients)"
};

// The names of the builder's methods, found again when ops are defined.
let known = { "count": -1, "names": new Set() };

function builderNames() {
    const count = listOps().length + listSeverals().length;
    if (count !== known.count) {
        known = { count, "names": new Set(Object.keys(createBuilder(new Graph()))) };
    }
    return known.names;
}

const isEager = (name) => typeof name === "string" && !Object.hasOwn(REFUSED, name) && builderNames().has(name);

// clear(), and each eager op once asked for.
const methods = {
    /** Frees every kept step of the eager ops. */
    "clear": () => steps.clear()
};

function lookUp(name) {
    if (Object.hasOwn(methods, name)) {
        return methods[name];
    }
    if (typeof name === "string" && Object.hasOwn(REFUSED, name)) {
        return () => Promise.reject(new TypeError(`gw.ops.eager.${name}() is not an eager op: ${REFUSED[name]}.`));
    }
    if (isEager(name)) {
        methods[name] = (...args) => callEager(name, args);
        return methods[name];
    }
    return undefined;
}

/** gw.ops.eager: each op of the builder on tensors, resolving to tensors; and clear(). */
export const eager = new Proxy(methods, {
    "get": (target, name) => lookUp(name),
    "has": (target, name) => name === "clear" || isEager(name),
    "ownKeys": () => ["clear", ...[...builderNames()].filter(isEager)],
    "getOwnPropertyDescriptor": (target, name) => {
        const value = name === "clear" || isEager(name) ? lookUp(name) : undefined;
        return value === undefined ? undefined : { value, "writable": false, "enumerable": true, "configurable": true };
    },
    "set": () => false,
    "defineProperty": () => false,
    "deleteProperty": () => false
});
