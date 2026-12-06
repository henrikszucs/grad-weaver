// Precision plans: { weights, activations }, a float dtype for weights by variable name and for
// layer outputs by layer name (see docs/plans/done/2026-12-01-precision-optimization.md). planFrom()
// is the plan a model has now; checkPlan() checks one against what a model has (tensors.js).

import { getDType, hasDType } from "../core/dtype/index.js";

// The dtype a value of the model has in the plan of a model now: a layer's first float output's.
function layerDType(values) {
    return values[0].dtype;
}

/** The plan a model has now, from its tensors (tensorsOf()): every weight and layer output. */
export function planFrom({ weights, layers }) {
    return {
        "weights": Object.fromEntries([...weights.values()].map(({ name, dtype }) => [name, dtype])),
        "activations": Object.fromEntries([...layers].map(([name, values]) => [name, layerDType(values)]))
    };
}

// A float dtype, by name or gw.dtypes object, as its name; `what` says where it was given.
export function floatDType(dtype, what) {
    const known = (typeof dtype === "string" || (dtype !== null && typeof dtype === "object")) && hasDType(dtype);
    if (!known || getDType(dtype).kind !== "float") {
        const shown = typeof dtype === "string" ? `"${dtype}"` : String(dtype?.name ?? dtype);
        throw new TypeError(`${what}: ${shown} is not a float dtype. Precision plans take float dtypes: "float16", "bfloat16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1", or another one by name or gw.dtypes.Float.`);
    }
    return getDType(dtype).name;
}

// The entries of one part of a plan, checked against the names the model has.
function entriesOf(part, known, kind) {
    if (part === undefined) {
        return new Map();
    }
    if (part === null || typeof part !== "object" || Array.isArray(part)) {
        throw new TypeError(`The precision plan's "${kind}" must be an object of names and dtypes.`);
    }
    const entries = new Map();
    for (const [name, dtype] of Object.entries(part)) {
        if (!known.has(name)) {
            const list = [...known.keys()];
            const shown = list.length > 12 ? `${list.slice(0, 12).join(", ")}, ... (${list.length} in all; gw.precision.planOf() lists them)` : list.join(", ");
            const what = kind === "weights" ? "weight" : "layer with float outputs";
            throw new RangeError(`The precision plan names ${what} "${name}", which this model does not have. Its ${kind === "weights" ? "weights" : "layers with float outputs"}: ${shown || "none"}.`);
        }
        entries.set(name, floatDType(dtype, kind === "weights" ? `The precision plan's weight "${name}"` : `The precision plan's outputs of layer "${name}"`));
    }
    return entries;
}

/**
 * A plan checked against a model's tensors (tensorsOf()): { weights, activations }, each a Map
 * of names to dtype names. Throws for anything but float dtypes and the model's names.
 */
export function checkPlan(plan, { weights, layers }) {
    if (plan === null || typeof plan !== "object" || Array.isArray(plan)) {
        throw new TypeError("A precision plan is an object: { weights: { <variable>: <dtype> }, activations: { <layer>: <dtype> } }.");
    }
    const extra = Object.keys(plan).filter((key) => key !== "weights" && key !== "activations");
    if (extra.length > 0) {
        throw new TypeError(`A precision plan has "weights" and "activations", not ${extra.map((key) => `"${key}"`).join(", ")}.`);
    }
    return { "weights": entriesOf(plan.weights, weights, "weights"), "activations": entriesOf(plan.activations, layers, "activations") };
}

/**
 * The dtype a weight keeps its master in, when it is used in `dtype` and its master was
 * `masterDType` before: what it was, unless that cannot hold `dtype`'s values; then `dtype`
 * itself for a native float, or the float a packed float widens to, as Layer.addVariable decides.
 * Integer codes (a scaled weight's) are kept in float32, or in what it was if that is wider.
 */
export function masterFor(dtype, masterDType) {
    const resolved = getDType(dtype);
    const holder = resolved.kind === "int" ? "float32" : (resolved.packed ? resolved.widen : resolved.name);
    return getDType(holder).bits > getDType(masterDType).bits ? holder : masterDType;
}
