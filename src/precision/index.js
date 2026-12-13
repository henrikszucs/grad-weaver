// Public gw.precision: precision plans for trained models (see
// docs/plans/done/2026-12-01-precision-optimization.md). planOf() is the plan a model has now,
// apply() makes a new model with a plan's dtypes, from the model's saved form (edit.js) and its
// values, as model.import() makes one from a file, and suggest() finds a plan (suggest.js).

import { requireOptions } from "../core/options.js";
import { checkDistribution, distributionFor } from "../model/distribution/options.js";
import { checkCompile, keptCompile, resourcesOf } from "../model/compile.js";
import { requireOptimizer } from "../model/build/index.js";
import { optimizerFromSettings } from "../optimizers/index.js";
import { applyPlan } from "./edit.js";
import { currentOf, internalsOf, modelOf } from "./model.js";
import { checkPlan, planFrom } from "./plan.js";
import { tensorsOf } from "./tensors.js";
import { overPrecision } from "./uniform.js";

export { suggest } from "./suggest.js";

/**
 * The plan a model has now: { weights, activations }, the dtype of every weight it trains (by
 * variable name) and of every layer's float outputs (by layer name).
 */
export function planOf(model) {
    return planFrom(tensorsOf(internalsOf(model, "planOf()").saved()));
}

/**
 * A new model with the dtypes of `plan` (what it leaves out keeps its dtype): the model's layers,
 * losses and metrics, its weights' values (narrowed weights keep their values as masters), a
 * fresh optimizer of its settings, on its resources with its compile options. The model itself
 * does not change.
 * - options.resources, options.compile, options.distribution: as for gw.model.create(), by default
 *   the model's; a `precision` in the compile options gives its dtype to every weight and layer
 *   output in float32 that the plan leaves out
 * - options.optimizer: the optimizer to train with; needed for one whose settings cannot be
 *   saved (a class of your own, a learning rate given as a function), as for gw.model.import()
 */
export async function apply(model, plan, options = {}) {
    const internals = internalsOf(model, "apply()");
    const { resources: givenResources, compile: givenCompile, optimizer, distribution: givenDistribution } = requireOptions(options, ["resources", "compile", "optimizer", "distribution"], "The options of gw.precision.apply()");
    if (optimizer !== undefined) {
        requireOptimizer(optimizer, "gw.precision.apply()");
    }
    const compile = givenCompile === undefined ? undefined : checkCompile(givenCompile);
    const resources = givenResources === undefined ? undefined : await resourcesOf(givenResources, "gw.precision.apply()");
    // A plan that does not fit the model fails at once, before waiting for the model's calls.
    const saved = internals.saved();
    const tensors = tensorsOf(saved);
    const checked = overPrecision(checkPlan(plan, tensors), tensors, compile?.precision);
    const current = await internals.read((parts) => currentOf(parts, saved));
    const on = resources ?? current.resources;
    const distribution = givenDistribution === undefined ? distributionFor(current.distribution, on) : checkDistribution(givenDistribution, on);
    return modelOf(applyPlan(saved, checked), current.values, {
        "resources": on,
        distribution,
        "compile": compile === undefined ? current.compile : keptCompile(compile),
        "optimizer": optimizer ?? optimizerFromSettings(current.settings),
        "notes": current.notes
    });
}
