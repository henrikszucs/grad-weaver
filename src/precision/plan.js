// Precision plans: { weights, activations }, a dtype for weights by variable name and for layer
// outputs by layer name (see docs/plans/done/2026-12-01-precision-optimization.md): a float, or for
// a weight of two dimensions or more "int8" or "int4", codes with a scale per channel of its last
// axis (a scaled weight, core/dtype/scaled.js; docs/plans/done/2026-12-06-integer-weights.md).
// planFrom() is the plan a model has now; checkPlan() checks one against what a model has
// (tensors.js).

import { getDType, hasDType } from "../core/dtype/index.js";
import { QUANTIZED_DTYPES } from "../model/quantize.js";

const FLOATS = "\"float16\", \"bfloat16\", \"fp8_e4m3\", \"fp8_e5m2\", \"fp4_e2m1\", or another one by name or gw.dtypes.Float";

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

// A dtype given by name or gw.dtypes object: its name, or null if there is no such dtype.
function nameOf(dtype) {
    const known = (typeof dtype === "string" || (dtype !== null && typeof dtype === "object")) && hasDType(dtype);
    return known ? getDType(dtype).name : null;
}

// A dtype as given, for a message.
function shownOf(dtype) {
    return typeof dtype === "string" ? `"${dtype}"` : String(dtype?.name ?? dtype);
}

// Names for a message: the first 12, and how many there are.
function listOf(names) {
    return names.length > 12 ? `${names.slice(0, 12).join(", ")}, ... (${names.length} in all)` : names.join(", ") || "none";
}

/**
 * A float dtype, by name or gw.dtypes object, as its name; `what` says where it was given, `rule`
 * what that place takes. Throws a TypeError for anything else.
 */
export function floatDType(dtype, what, rule) {
    const name = nameOf(dtype);
    if (name === null || getDType(name).kind !== "float") {
        throw new TypeError(`${what}: ${shownOf(dtype)} is not a float dtype. ${rule}`);
    }
    return name;
}

/**
 * A dtype for weights, by name or gw.dtypes object, as its name: a float, "int8" or "int4" (for
 * weights of two dimensions or more, which this does not check); `what` says where it was given.
 */
export function weightDTypeOf(dtype, what) {
    const name = nameOf(dtype);
    return QUANTIZED_DTYPES.includes(name) ? name : floatDType(dtype, what, `Weights take float dtypes (${FLOATS}), and those of two dimensions or more "int8" and "int4".`);
}

// A weight's dtype in a plan, as its name: a float, or "int8" or "int4" for a weight of two
// dimensions or more (`weights`: the model's, tensorsOf()).
function weightDType(dtype, { name, shape }, weights) {
    const what = `The precision plan's weight "${name}"`;
    const resolved = weightDTypeOf(dtype, what);
    if (QUANTIZED_DTYPES.includes(resolved) && shape.length < 2) {
        const scalable = [...weights.values()].filter((each) => each.shape.length >= 2).map((each) => each.name);
        throw new RangeError(`${what}: "${resolved}" is for weights of two dimensions or more, with a scale per channel of the last axis, but "${name}" has shape [${shape.join(", ")}]: a bias or a normalization parameter keeps a float dtype. The weights that take "int8" and "int4": ${listOf(scalable)}.`);
    }
    return resolved;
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
            const shown = list.length > 12 ? `${listOf(list)}; gw.precision.planOf() lists them` : listOf(list);
            const what = kind === "weights" ? "weight" : "layer with float outputs";
            throw new RangeError(`The precision plan names ${what} "${name}", which this model does not have. Its ${kind === "weights" ? "weights" : "layers with float outputs"}: ${shown}.`);
        }
        entries.set(name, kind === "weights"
            ? weightDType(dtype, known.get(name), known)
            : floatDType(dtype, `The precision plan's outputs of layer "${name}"`, `Layer outputs take float dtypes: ${FLOATS} ("int8" and "int4" are for weights).`));
    }
    return entries;
}

/**
 * A plan checked against a model's tensors (tensorsOf()): { weights, activations }, each a Map
 * of names to dtype names. Throws for names the model does not have, and for dtypes other than
 * floats and, for weights of two dimensions or more, "int8" and "int4".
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
