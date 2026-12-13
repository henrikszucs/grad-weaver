// Public gw.precision.suggest() (see "Measuring" and "Searching" in
// docs/plans/done/2026-12-01-precision-optimization.md): finds the plan whose weights take the fewest
// bytes in a file and that keeps to a goal. It measures a copy of the model on one resource
// whose weights are set to their values rounded to each plan's dtypes (int8 and int4: the values
// their codes stand for, as fakeQuantize gives them): what the ops of the applied plan calculate
// from (edit.js), so each measurement is the applied model's, without a model compiled per plan. It measures every candidate (candidates.js) alone, then searches
// (search.js); then it applies the plan found and measures that model too, for the report,
// taking steps back while it misses the goal (only a GPU's rounding could make it).

import { getResource } from "../backend/registry.js";
import { castValues, getDType } from "../core/dtype/index.js";
import { BATCH_SIZE } from "../data/dataset.js";
import { resourcesOf } from "../model/compile.js";
import { scaledValues } from "../model/quantize.js";
import { optimizerFromSettings } from "../optimizers/index.js";
import { candidatesOf, fileBytesOf } from "./candidates.js";
import { applyPlan } from "./edit.js";
import { checkGoal, checkSuggestOptions, costOf } from "./goal.js";
import { currentOf, internalsOf, modelOf, predictionPeak } from "./model.js";
import { search } from "./search.js";
import { tensorsOf } from "./tensors.js";

// The plan of a choice of candidates, as checkPlan() gives plans: Maps of names to dtypes.
function choicePlan(candidates, choice) {
    const plan = { "weights": new Map(), "activations": new Map() };
    for (const [index, dtype] of choice) {
        plan.weights.set(candidates[index].name, dtype);
    }
    return plan;
}

// A model's evaluation on `data`: { loss (its losses summed with their weights), metrics }.
async function measure(model, data, lossWeights) {
    const { losses, metrics } = await model.evaluate(data);
    return { "loss": losses.reduce((sum, loss, index) => sum + lossWeights[index] * loss, 0), metrics };
}

// Measures the copy of the model with the weights of a choice rounded, setting only those that
// differ from the last measurement's. `values` are the weights as kept (masters unrounded).
function measurer(copy, candidates, values, data, lossWeights) {
    const set = new Map();
    const rounded = new Map();
    const valuesOf = (index, dtype) => {
        const { name, shape, masterDType } = candidates[index];
        const kept = values.get(name);
        if (dtype === undefined) {
            return kept;
        }
        const key = `${index}:${dtype}`;
        if (!rounded.has(key)) {
            rounded.set(key, getDType(dtype).kind === "int" ? scaledValues(kept, shape, masterDType, dtype) : castValues(castValues(kept, dtype), masterDType));
        }
        return rounded.get(key);
    };
    return async (choice) => {
        const changes = candidates.map((candidate, index) => [index, choice.get(index)]).filter(([index, dtype]) => set.get(index) !== dtype);
        if (changes.length > 0) {
            await internalsOf(copy, "suggest()").read(({ variables }) => {
                for (const [index, dtype] of changes) {
                    variables.set(candidates[index].name, valuesOf(index, dtype).slice());
                    set.set(index, dtype);
                }
            });
        }
        return measure(copy, data, lossWeights);
    };
}

// The peak memory of the prediction step with a plan, on a local resource; null on another
// instance's, whose steps are compiled there.
function peakOf(saved, resource, compile, batch) {
    const local = getResource(resource).backend !== "remote";
    return (plan) => (local ? predictionPeak(applyPlan(saved, plan), resource, compile, batch) : null);
}

// The largest magnitude among values.
function largestOf(values) {
    let largest = 0;
    for (const value of values) {
        largest = Math.max(largest, Math.abs(value));
    }
    return largest;
}

/**
 * Finds the plan whose weights take the fewest bytes and that keeps to the goal (see the
 * declarations, and goal.js for the options). The model does not change.
 */
export async function suggest(model, options) {
    const internals = internalsOf(model, "suggest()");
    const { data, "goal": given, dtypes, resource } = checkSuggestOptions(options);
    const saved = internals.saved();
    const metricCount = saved.model.metrics.names.length;
    const goal = checkGoal(given, metricCount);
    if (resource !== undefined) {
        await resourcesOf([resource], "gw.precision.suggest()");
    }
    const current = await internals.read((parts) => currentOf(parts, saved));
    const on = resource ?? current.resources[0];
    const tensors = tensorsOf(saved);
    const candidates = candidatesOf(saved, tensors, dtypes);
    const { lossWeights } = saved.model;
    const settings = { "resources": [on], "compile": current.compile, "optimizer": null, "notes": current.notes };
    const weigh = (choice) => fileBytesOf(tensors, choicePlan(candidates, choice));
    const peak = peakOf(saved, on, current.compile, data[BATCH_SIZE]);
    const measures = (plan, measured) => ({ "loss": measured.loss, "metrics": measured.metrics, "fileBytes": fileBytesOf(tensors, plan), "memoryBytes": peak(plan) });
    let evaluations = 0;

    const copy = await modelOf(saved, current.values, settings);
    let baseline;
    let costOfMeasure;
    let found;
    try {
        const measured = measurer(copy, candidates, current.values, data, lossWeights);
        const evaluate = (choice) => {
            evaluations++;
            return measured(choice);
        };
        baseline = await evaluate(new Map());
        costOfMeasure = costOf(goal, baseline);
        const cost = async (choice) => costOfMeasure(await evaluate(choice));
        found = await search({ candidates, cost, "budget": goal.budget, weigh, "maxBytes": goal.maxBytes });
    } finally {
        await copy.dispose();
    }

    // The plan applied, measured; steps taken back while it misses the goal.
    let { choice } = found;
    const steps = [...found.steps];
    let checked = null;
    while (checked === null) {
        const plan = choicePlan(candidates, choice);
        // As apply() makes it, with its optimizer, so that its diagnostics are the ones it gives.
        const applied = await modelOf(applyPlan(saved, plan), current.values, { ...settings, "optimizer": optimizerFromSettings(current.settings) });
        try {
            const measured = await measure(applied, data, lossWeights);
            evaluations++;
            if (costOfMeasure(measured) <= goal.budget || steps.length === 0) {
                checked = { plan, measured, "diagnostics": applied.diagnostics(on) };
            }
        } finally {
            await applied.dispose();
        }
        if (checked === null) {
            const [index, , previous] = steps.pop();
            choice = new Map(choice);
            if (previous === undefined) {
                choice.delete(index);
            } else {
                choice.set(index, previous);
            }
        }
    }

    return {
        "plan": { "weights": Object.fromEntries(checked.plan.weights), "activations": {} },
        "goalMet": costOfMeasure(checked.measured) <= goal.budget && (goal.maxBytes === null || weigh(choice) <= goal.maxBytes),
        "baseline": measures(choicePlan(candidates, new Map()), baseline),
        "planned": measures(checked.plan, checked.measured),
        "tensors": candidates.map((candidate, index) => {
            const planned = choice.get(index) ?? candidate.dtype;
            return {
                "kind": candidate.kind, "name": candidate.name, "shape": candidate.shape, "dtype": candidate.dtype, planned,
                "bytes": { "before": candidate.bytes(candidate.dtype), "planned": candidate.bytes(planned) },
                "largest": largestOf(current.values.get(candidate.name)),
                "cost": Object.fromEntries(found.costs[index])
            };
        }),
        evaluations,
        "diagnostics": checked.diagnostics
    };
}
