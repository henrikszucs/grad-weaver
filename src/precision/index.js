// Public gw.precision: precision plans for trained models (see
// docs/plans/2026-12-01-precision-optimization.md). planOf() is the plan a model has now, and
// apply() makes a new model with a plan's dtypes, from the model's saved form (edit.js) and its
// values, as model.load() makes one from a file. suggest() is declared, and not implemented yet.

import { castValues } from "../core/dtype/index.js";
import { notImplemented } from "../errors.js";
import { rebuildModel } from "../model/build/index.js";
import { requireObject } from "../model/checks.js";
import { checkCompile, resourcesOf } from "../model/compile.js";
import { modelFrom } from "../model/index.js";
import { INTERNALS, Model } from "../model/model.js";
import { Optimizer, optimizerFromSettings, optimizerSettings } from "../optimizers/index.js";
import { applyPlan } from "./edit.js";
import { checkPlan, planFrom } from "./plan.js";
import { tensorsOf } from "./tensors.js";

// The internals of a model (Model[INTERNALS]()), for the function `what`.
function internalsOf(model, what) {
    if (!(model instanceof Model)) {
        throw new TypeError(`gw.precision.${what} needs a model, made by gw.model.create(), load() or gw.precision.apply().`);
    }
    return model[INTERNALS]();
}

/**
 * The plan a model has now: { weights, activations }, the dtype of every weight it trains (by
 * variable name) and of every layer's float outputs (by layer name).
 */
export function planOf(model) {
    return planFrom(tensorsOf(internalsOf(model, "planOf()").saved()));
}

// The values of the saved variables but the metrics' accumulators, as each is kept (masters
// unrounded): name -> a copy of its values.
async function valuesOf(built, store, saved) {
    const metrics = new Set(built.metricVariables);
    const values = new Map();
    for (const { name } of saved.graph.variables) {
        if (!metrics.has(name)) {
            values.set(name, (typeof store.hostData === "function" ? await store.hostData(name) : store.get(name).data).slice());
        }
    }
    return values;
}

/**
 * A new model with the dtypes of `plan` (what it leaves out keeps its dtype): the model's layers,
 * losses and metrics, its weights' values (narrowed weights keep their values as masters), a
 * fresh optimizer of its settings, on its resources with its compile options. The model itself
 * does not change.
 * - options.resources, options.compile: as for gw.model.create()
 * - options.optimizer: the optimizer to train with; needed for one whose settings cannot be
 *   saved (a class of your own, a learning rate given as a function), as for gw.model.load()
 */
export async function apply(model, plan, options = {}) {
    const internals = internalsOf(model, "apply()");
    const { resources: givenResources, compile: givenCompile, optimizer } = requireObject(options, "The options of gw.precision.apply()");
    const extra = Object.keys(options).filter((key) => !["resources", "compile", "optimizer"].includes(key));
    if (extra.length > 0) {
        throw new TypeError(`gw.precision.apply() takes the options "resources", "compile" and "optimizer", not ${extra.map((key) => `"${key}"`).join(", ")}.`);
    }
    if (optimizer !== undefined && !(optimizer instanceof Optimizer)) {
        throw new TypeError("gw.precision.apply(): \"optimizer\" must be an optimizer, e.g. new gw.optimizers.Adam().");
    }
    const compile = givenCompile === undefined ? undefined : checkCompile(givenCompile);
    const resources = givenResources === undefined ? undefined : await resourcesOf(givenResources, "gw.precision.apply()");
    // A plan that does not fit the model fails at once, before waiting for the model's calls.
    const saved = internals.saved();
    const checked = checkPlan(plan, tensorsOf(saved));
    const current = await internals.read(async ({ built, variables, ...rest }) => ({
        ...rest,
        "values": await valuesOf(built, variables, saved),
        "settings": built.optimizer ? optimizerSettings(built.optimizer) : null
    }));
    const edited = applyPlan(saved, checked);
    const on = resources ?? current.resources;
    const built = rebuildModel(edited, { "optimizer": optimizer ?? optimizerFromSettings(current.settings) }, { "parallel": on.length > 1 });
    built.initial = new Map(edited.graph.variables
        .filter(({ name }) => current.values.has(name))
        .map(({ name, masterDType }) => [name, castValues(current.values.get(name), masterDType)]));
    built.training = null;
    return modelFrom(built, on, compile ?? current.compile);
}

/** Finds a plan from measurements (step 2 of the plan). */
export async function suggest() {
    throw notImplemented("gw.precision.suggest()");
}
