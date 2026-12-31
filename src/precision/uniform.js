// The compile option `precision`, a model's float dtype (decision 3 of
// docs/plans/done/2026-12-08-solid-backends.md): a precision plan that gives the dtype to every weight
// and layer output in float32, the default, applied as gw.precision.apply() applies one (edit.js),
// so it rounds values, and in float16 and bfloat16 its layers' products calculate in that dtype
// (edit.js). Weights and outputs of another
// dtype, chosen when the layers were made, keep it; a plan applied later overrides it tensor by
// tensor. withPrecision() makes a model's built parts so, at create() and import().

import { castValues } from "../core/dtype/index.js";
import { initialValues } from "../core/runtime/variables/values.js";
import { rebuildModel, saveParts } from "../model/build/index.js";
import { applyPlan } from "./edit.js";
import { checkPlan, floatDType } from "./plan.js";
import { tensorsOf } from "./tensors.js";

// What the option replaces: the float dtype that weights and layers have unless they choose one.
const DEFAULT = "float32";

/**
 * The compile option `precision` as given (a float dtype, by name or gw.dtypes object), as its
 * name. Throws for anything else, int8 and int4 included: those are for weights, in a plan.
 */
export function precisionOf(given) {
    return floatDType(given, "\"compile.precision\"", "The option takes float dtypes (\"float16\", \"bfloat16\", \"fp8_e4m3\", ..., by name or gw.dtypes object). Weights in \"int8\" or \"int4\" are a precision plan's: gw.precision.apply().");
}

/**
 * The uniform plan of `dtype` for a model's tensors (tensorsOf()): every trained weight and every
 * layer whose float outputs are in float32 gets `dtype`; checked, as checkPlan() returns a plan.
 */
function uniformPlan(tensors, dtype) {
    const weights = [...tensors.weights.values()].filter((weight) => weight.dtype === DEFAULT).map(({ name }) => [name, dtype]);
    const layers = [...tensors.layers].filter(([, values]) => values[0].dtype === DEFAULT).map(([name]) => [name, dtype]);
    return checkPlan({ "weights": Object.fromEntries(weights), "activations": Object.fromEntries(layers) }, tensors);
}

/**
 * A checked plan over the uniform plan of `precision` (a dtype name, or undefined for none): its
 * own entries win.
 */
export function overPrecision(plan, tensors, precision) {
    if (precision === undefined) {
        return plan;
    }
    const uniform = uniformPlan(tensors, precision);
    return {
        "weights": new Map([...uniform.weights, ...plan.weights]),
        "activations": new Map([...uniform.activations, ...plan.activations])
    };
}

/**
 * A model's built parts (buildModel() or readModel()) with the uniform plan of `precision` (a dtype
 * name, or undefined) applied: built again from the edited saved form, its variables starting
 * where the given parts' start (their `initial` values, or else their initializers'), cast to
 * what each is kept in now, its training counters, its layers' description (and the weights that
 * freezing them froze) and their release kept. The parts as given when the plan changes nothing.
 */
export function withPrecision(built, precision, { parallel }) {
    if (precision === undefined) {
        return built;
    }
    const saved = saveParts(built);
    const tensors = tensorsOf(saved);
    const plan = uniformPlan(tensors, precision);
    if (plan.weights.size === 0 && plan.activations.size === 0) {
        return built;
    }
    const edited = applyPlan(saved, plan);
    const metrics = new Set(built.metricVariables);
    const starts = startsOf(built, edited, metrics);
    const rebuilt = rebuildModel(edited, { "optimizer": built.optimizers ?? built.optimizer ?? null }, { parallel, starts });
    const initial = new Map();
    const savedNames = new Set(edited.graph.variables.map(({ name }) => name));
    for (const variable of rebuilt.graph.variables.values()) {
        const { name, masterDType } = variable;
        if (starts.has(name) || startsAsBefore(built, variable, savedNames, metrics)) {
            continue;
        }
        const before = built.graph.variables.get(name);
        const fromFile = built.incoming?.names.has(name) === true;
        const given = built.initial?.get(name) ?? (before !== undefined && !metrics.has(name) && !fromFile ? initialValues(before) : null);
        if (given !== null) {
            initial.set(name, castValues(given, masterDType));
        }
    }
    rebuilt.initial = initial;
    const { incoming } = built;
    if (incoming) {
        // A file's values, as they are read, in what each variable is kept in now.
        rebuilt.incoming = Object.assign((place) => incoming((name, data) => {
            const variable = rebuilt.graph.variables.get(name);
            return variable === undefined ? undefined : place(name, castValues(data, variable.masterDType));
        }), { "names": incoming.names, "close": incoming.close });
    }
    rebuilt.training = built.training ?? null;
    rebuilt.notes = built.notes;
    rebuilt.release = built.release;
    rebuilt.layers = built.layers;
    rebuilt.frozen = built.frozen;
    return rebuilt;
}

/**
 * How the variables of the parts made again from `edited` start, by name (rebuildModel()'s
 * `starts`): as those of `built` they are made from, which draw their values when a store first
 * uses them (variables/values.js), so that weights a file fills are never drawn. That gives the
 * values drawn at once and cast: a stream is named by its variable and an initializer's seed is
 * its own, so when it draws does not matter. Not where the plan changes a variable's master dtype
 * (precision float64 keeps float32's values, drawn and cast at once), nor for a metric's variables,
 * which start from zeros, a loaded model's values (`initial`) or those a file gives (`incoming`).
 */
function startsOf(built, edited, metrics) {
    const masters = new Map(edited.graph.variables.map(({ name, masterDType }) => [name, masterDType]));
    const starts = new Map();
    for (const { name, masterDType, initializer, initialValue, seedName } of built.graph.variables.values()) {
        const given = built.initial?.has(name) === true || built.incoming?.names.has(name) === true;
        if (!given && !metrics.has(name) && masters.get(name) === masterDType) {
            starts.set(name, { initializer, initialValue, seedName });
        }
    }
    return starts;
}

/**
 * True for a variable that the model made again makes itself, not from the saved form (an
 * optimizer's slots and step count, the sums of gradient accumulation, the loss scale), held as
 * before: it starts from its own initializer, the same as the one before (the same optimizer and
 * settings make it, from zeros or a constant), when a store first uses it. Before, its values were
 * made at create() and copied: Adam's two slots a weight, 220 M numbers for BERT-base.
 */
function startsAsBefore(built, variable, savedNames, metrics) {
    const before = built.graph.variables.get(variable.name);
    const given = built.initial?.has(variable.name) === true || built.incoming?.names.has(variable.name) === true;
    return before !== undefined && !savedNames.has(variable.name) && !given && !metrics.has(variable.name) && before.dtype === variable.dtype && before.masterDType === variable.masterDType;
}
