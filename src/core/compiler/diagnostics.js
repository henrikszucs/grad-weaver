// Diagnostics: what the compiler has to tell about a model on a resource, as a list that code
// can filter and people can read (model.diagnostics(), and CompileError.diagnostics).
//
// Each is { level, code, message, resource, dtype?, computeDType?, storageDType?, ops, layers }:
// - "error":   the model cannot run there; model.create() rejects with a CompileError that
//              lists every error.
// - "warning": it runs, but not as its dtypes suggest: a dtype is calculated in a wider one
//              (the results are the dtype's, the speed is the wider one's), or work moved to the
//              host, which costs transfers.
// - "info":    the same, caused only by built-in parts (losses, metrics, the optimizer), which
//              keep their small sums in float64. Nothing to do about it.
//
// Codes:
// - "dtype-widened":  calculated in `computeDType` (and stored as `storageDType`, where the
//                     device says), and rounded back to `dtype` after each op
// - "dtype-on-host":  the device cannot hold `dtype`, so the work on it runs on the host
// - "op-on-host":     the device has no kernel for `ops` on `dtype`, so they run on the host
// - "op-on-fallback": the device's backend has no kernel for `ops`, so they run on `fallback`, the
//                     resource of compile.fallback, values moving between the two through the host
// - "master-weights": `variables` of `dtype` are kept and trained in `masterDType`, and every
//                     forward pass uses them rounded to `dtype` (an info)
// - "kernel-missing", "kernel-not-found", "kernel-not-usable", "kernel-not-applicable": errors
//                     of kernel selection and of the compile option `kernels`
// - "many-ops":       a layer of more than MANY_OPS ops in a pass (a recurrent layer unrolled
//                     over long sequences), which is slow to compile and to run (a warning)
// - "export-opset-raised", "export-codes-widened": what an ONNX export of int4 weights did, the
//                     opset raised to 21 or the codes written as int8 (infos of the model itself,
//                     model/notes.js)
// - "import-int64-input": an input of an imported ONNX file declared int64, which takes int32
//                     (an info of the model itself)
// - "import-compile-skipped": a Keras file's compile settings not read, so the imported model
//                     predicts (a warning of the model itself)
// - "resource-idle":  a resource of a model with distribution "replicas" that gets no part of a
//                     training batch (an info, model/distribution/balanced.js)
//
// An executable records raw notes ({ code, dtype, computeDType, storageDType, onHost, op,
// scope }, one per instruction); summarize() merges those of all steps of a model. A model's own
// notes (how an import converted a file) are about the model, not a resource, and have none
// (model/notes.js lists them beside these).

import { getDType } from "../dtype/index.js";
import { isBuiltInScope } from "../naming.js";

// The scopes of built-in parts, and none. Every other scope is a layer of the user's.
const isBuiltIn = (scope) => scope === null || isBuiltInScope(scope);

const list = (items) => [...items].sort().join(", ");

const LEVELS = ["error", "warning", "info"];

/** Orders diagnostics by level, errors first, keeping the order of those of one level. */
export const byLevel = (a, b) => LEVELS.indexOf(a.level) - LEVELS.indexOf(b.level);

export function compileError(code, message, details = {}) {
    return { "level": "error", code, message, "ops": [], "layers": [], ...details };
}

function messageOf(code, { dtype, computeDType, storageDType, onHost, ops, fallback }, resource) {
    switch (code) {
        case "dtype-widened": {
            const where = onHost ? `on the host for resource "${resource}"` : `on resource "${resource}"`;
            const stored = storageDType && storageDType !== computeDType ? `, stored as ${storageDType},` : "";
            const { kind, packed } = getDType(dtype);
            // Native integers wrap, packed ones saturate, floats and codebooks round.
            const back = kind !== "int" ? "rounded" : (packed ? "saturated" : "wrapped");
            return `${dtype} is not calculated natively ${where}: it is calculated in ${computeDType}${stored} and each result is ${back} back to ${dtype}. The results are ${dtype}'s; the speed is ${computeDType}'s.`;
        }
        case "dtype-on-host":
            return `Resource "${resource}" cannot hold ${dtype}, so the work on it runs on the host (${list(ops)}), and values move between the device and the host.`;
        case "op-on-fallback":
            return `Resource "${resource}" has no kernel for ${list(ops)}, so it runs on resource "${fallback}" (compile.fallback), and values move between the two through the host.`;
        default:
            return `Resource "${resource}" has no kernel for ${list(ops)} on ${dtype}, so it runs on the host, and values move between the device and the host.`;
    }
}

// One "master-weights" info per dtype that has variables with master weights.
function masterWeights(variables, resource) {
    const byDType = new Map();
    for (const variable of variables) {
        const key = `${variable.dtype}|${variable.masterDType}`;
        byDType.set(key, [...(byDType.get(key) ?? []), variable]);
    }
    return [...byDType.values()].map((group) => {
        const { dtype, masterDType } = group[0];
        const names = group.map((variable) => variable.name).sort();
        // A scaled weight is rounded to codes with a scale per channel.
        const rounded = getDType(dtype).kind === "int" ? `${dtype} codes with a scale per channel of the last axis` : dtype;
        return {
            "level": "info",
            "code": "master-weights",
            "message": `${names.length === 1 ? "Variable" : "Variables"} ${names.join(", ")} of ${dtype} ${names.length === 1 ? "is" : "are"} kept and trained in ${masterDType}: every forward pass uses ${names.length === 1 ? "it" : "them"} rounded to ${rounded}, and the optimizer updates the ${masterDType} master. evaluate() and predict() with { weights: "master" } measure the masters instead.`,
            resource,
            dtype,
            masterDType,
            "ops": [],
            // A layer's variables are named "<layer>/<variable>".
            "layers": [...new Set(names.map((name) => name.slice(0, Math.max(0, name.lastIndexOf("/")))))].filter(Boolean).sort(),
            "variables": names
        };
    });
}

// A layer of more ops than this in one pass gets a "many-ops" warning: an LSTM unrolled over about
// 550 steps (one with an activation of its own: else it is one op), a GRU over about 430.
const MANY_OPS = 10000;

/**
 * The layers of more than MANY_OPS ops in the pass that gives `values` (a model's inference
 * outputs): [{ layer, ops }], by name.
 */
export function layersOfManyOps(values) {
    const counts = new Map();
    const seen = new Set();
    const pending = values.map((value) => value.node);
    while (pending.length > 0) {
        const node = pending.pop();
        if (!seen.has(node)) {
            seen.add(node);
            if (!isBuiltIn(node.scope)) {
                counts.set(node.scope, (counts.get(node.scope) ?? 0) + 1);
            }
            node.inputs.forEach((input) => pending.push(input.node));
        }
    }
    return [...counts].filter(([, ops]) => ops > MANY_OPS).map(([layer, ops]) => ({ layer, ops })).sort((a, b) => (a.layer < b.layer ? -1 : 1));
}

// One "many-ops" warning per layer of `manyOps` (layersOfManyOps()).
function manyOpsWarnings(manyOps, resource) {
    return manyOps.map(({ layer, ops }) => ({
        "level": "warning",
        "code": "many-ops",
        "message": `Layer "${layer}" is ${ops} ops in each pass, which makes the model slow to compile, and slower to run than fewer, larger ops would. A recurrent layer that is not one op (a SimpleRNN, a GRU without resetAfter or a bias, an activation of one's own) is unrolled into ops for every step of its sequences: shorter sequences make fewer.`,
        resource,
        "ops": [],
        "layers": [layer]
    }));
}

/**
 * Merges the notes of a model's steps into diagnostics for a resource: one per code and dtype
 * (and compute dtype), with the ops and layers involved, one per dtype that has variables with
 * master weights (`masterVariables`), and one per layer of many ops (`manyOps`, from
 * layersOfManyOps()). Errors first, then warnings, then infos.
 */
export function summarize(notes, resource, masterVariables = [], manyOps = []) {
    const merged = new Map();
    for (const note of notes) {
        const key = [note.code, note.dtype, note.computeDType, note.onHost, note.fallback].join("|");
        if (!merged.has(key)) {
            merged.set(key, { ...note, "ops": new Set(), "scopes": new Set() });
        }
        const entry = merged.get(key);
        entry.ops.add(note.op);
        entry.scopes.add(note.scope);
    }
    const diagnostics = [...merged.values()].map((entry) => {
        const { code, dtype, computeDType, storageDType, ops, scopes } = entry;
        // Work moved for built-in parts alone needs no action.
        const level = code !== "dtype-widened" && [...scopes].every(isBuiltIn) ? "info" : "warning";
        const diagnostic = {
            level,
            code,
            "message": messageOf(code, entry, resource),
            resource,
            dtype,
            "ops": [...ops].sort(),
            "layers": [...scopes].filter((scope) => scope !== null).sort()
        };
        if (code === "op-on-fallback") {
            diagnostic.fallback = entry.fallback;
        }
        if (code === "dtype-widened") {
            diagnostic.computeDType = computeDType;
            if (storageDType) {
                diagnostic.storageDType = storageDType;
            }
        }
        return diagnostic;
    });
    diagnostics.push(...masterWeights(masterVariables, resource), ...manyOpsWarnings(manyOps, resource));
    const order = (a, b) => (a === b ? 0 : (String(a) < String(b) ? -1 : 1));
    return diagnostics.sort((a, b) => LEVELS.indexOf(a.level) - LEVELS.indexOf(b.level)
        || order(a.code, b.code) || order(a.dtype, b.dtype) || order(a.computeDType, b.computeDType));
}
