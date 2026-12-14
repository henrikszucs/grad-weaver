// What gw.precision reads of a model and how it makes one: a model's saved form and values, read
// through its call queue (Model[INTERNALS]() in model/model.js), so that no step changes them
// meanwhile; a model built from an edited saved form with such values, as model.import() builds
// one from a file; and the memory the prediction step of such a form plans for.

import { getResource } from "../backend/registry.js";
import { castValues } from "../core/dtype/index.js";
import { rebuildModel, saveParts } from "../model/build/index.js";
import { compileSteps } from "../model/compile.js";
import { isParallel } from "../model/distribution/options.js";
import { modelFrom } from "../model/index.js";
import { INTERNALS, Model } from "../model/model.js";
import { optimizerSettings } from "../optimizers/index.js";

/**
 * A model's parts for the function `what` of gw.precision:
 * - saved():   its saved form (saveParts()); throws once the model is disposed
 * - read(fn):  runs fn({ built, variables, resources, compile, distribution }) as a call of the
 *              model, after the calls before it
 */
export function internalsOf(model, what) {
    if (!(model instanceof Model)) {
        throw new TypeError(`gw.precision.${what} needs a model, made by gw.model.create(), gw.model.import() or gw.precision.apply().`);
    }
    const { built, runner, compile, queue, distribution } = model[INTERNALS]();
    return {
        "saved": () => {
            if (queue.disposed) {
                throw new Error("This model has been disposed.");
            }
            return saveParts(built);
        },
        "read": (fn) => queue.enqueue(() => fn({ built, compile, distribution, "variables": runner.variables, "resources": runner.resources }))
    };
}

/**
 * What a model is made again from (in a call of read()): its resources, its compile options and
 * how it is distributed, its optimizer's settings, and the values of the variables of its saved form (`saved`) but the
 * metrics' accumulators, as each is kept (masters unrounded): name -> a copy.
 */
export async function currentOf({ built, variables, resources, compile, distribution }, saved) {
    const metrics = new Set(built.metricVariables);
    const values = new Map();
    for (const { name } of saved.graph.variables) {
        if (!metrics.has(name)) {
            values.set(name, (await variables.hostData(name)).slice());
        }
    }
    return { resources, compile, distribution, values, "settings": built.optimizers ?? built.optimizer ? optimizerSettings(built.optimizers ?? built.optimizer) : null, "notes": built.notes };
}

/**
 * A model of an edited saved form (`edited`), whose variables start from `values` (by name, cast
 * to what each is kept in; the others from zero), with `optimizer` (or none), on `resources`,
 * which share its work as `distribution` says (the option, checked, or null), keeping the `notes`
 * of the model it was made from (notes.js).
 */
export function modelOf(edited, values, { resources, compile, optimizer, distribution = null, notes = undefined }) {
    const built = rebuildModel(edited, { optimizer }, { "parallel": isParallel(resources, distribution) });
    built.notes = notes;
    built.initial = new Map(edited.graph.variables
        .filter(({ name }) => values.has(name))
        .map(({ name, masterDType }) => [name, castValues(values.get(name), masterDType)]));
    built.training = null;
    return modelFrom(built, resources, compile, distribution);
}

/**
 * The peak memory of the prediction step of an edited saved form for `batch` samples on a local
 * resource, from the step's memory plan: compiled, not run.
 */
export function predictionPeak(edited, resource, compile, batch) {
    const { backend, device } = getResource(resource);
    const { predict } = compileSteps(rebuildModel(edited), { resource, backend, device }, compile, ["predict"]);
    try {
        return predict.plan(batch).peakMemory;
    } finally {
        predict.dispose();
    }
}
