// Public gw.model: create() builds a model from layers, losses, metrics and an optimizer
// (build/), and importModel() (gw.model.import) rebuilds a saved one from its file
// (import-model.js); both resolve to a Model (model.js). The other files of this folder are
// the Model's working parts.

import { buildModel } from "./build/index.js";
import { requireOptions } from "../core/options.js";
import { withPrecision } from "../precision/uniform.js";
import { checkCompile, keptCompile, resourcesOf } from "./compile.js";
import { chooseDistribution } from "./distribution/auto.js";
import { checkDistribution, dividedWhereNeeded, isParallel } from "./distribution/options.js";
import { readImported } from "./import-model.js";
import { Model, READY } from "./model.js";

export { Model };

/**
 * Creates a model.
 * @param options
 * - inputs:      the input layers
 * - outputs:     the output layers (or layer.output(index))
 * - losses:      one loss per output; without them (and without phases) the model only predicts,
 *                and takes no optimizer, metrics, loss weights or sample weights
 * - optimizer:   an optimizer
 * - phases:      in place of losses and optimizer: several training steps run in turn on each
 *                batch, [{ name, objectives, objectiveWeights, trains, optimizer }] (build/phases.js)
 * - metrics:     default none; of a model with phases, each measures an output against a target
 *                that the dataset then gives for it
 * - lossWeights: one weight per loss. Default 1 for each.
 * - sampleWeights: true for a model whose losses weigh each sample by the `weight` its dataset's
 *                loader returns. Default false.
 * - generation:  true for a model that writes, one token at a time: generate() and decoder()
 *                (build/decoding.js, generation/); { input } for one that writes one of several
 *                inputs, given the others (build/held.js). Default false.
 * - resources:   resource ids. Default: a "js" resource, added if needed.
 * - compile:     { kernels, fusion, rewrites, hoisting, fallback, precision, accumulate }: force a
 *                kernel for an op by name, or turn element-wise fusion or the rewrite rules off (for
 *                debugging), or the work on weights alone kept between runs (core/runtime/executable/
 *                kept-work.js);
 *                where an op runs that the backend has no kernel for: "error" (the default) or
 *                "resource:<id>" of a "js" resource; and the model's float dtype, for every
 *                weight and layer output in float32 (precision/uniform.js); and what the products'
 *                float sums are added up in: "float64" (the default) or "float32", faster on the
 *                CPU (build/sums.js)
 * - distribution: how several resources share the work: "replicas", a load balancer, or
 *                "sections", a part of the model on each, or an object with that `mode` and its
 *                options (distribution/options.js). Default: equal shares of every batch.
 */
export async function create(options) {
    requireOptions(options, ["inputs", "outputs", "losses", "metrics", "lossWeights", "sampleWeights", "generation", "optimizer", "phases", "resources", "compile", "distribution"], "The options of model.create()");
    const compile = checkCompile(options.compile);
    let resources = await resourcesOf(options.resources, "model.create()");
    // Of a model with phases, every optimizer accumulates alike (build/phases.js).
    const optimizer = Array.isArray(options.phases) ? options.phases[0]?.optimizer : options.optimizer;
    let distribution = dividedWhereNeeded(checkDistribution(options.distribution, resources), { "accumulation": optimizer?.accumulationSteps ?? 1 });
    let built = null;
    if (distribution?.mode === "auto") {
        // Built once to be estimated (auto.js), and again where the mode chosen splits the training step.
        built = buildModel(options, { "parallel": false, "accumulate": compile.accumulate });
        try {
            ({ resources, distribution } = await chooseDistribution(built, resources));
        } catch (error) {
            built.release();
            throw error;
        }
        if (isParallel(resources, distribution)) {
            built.release();
            built = null;
        }
    }
    built ??= buildModel(options, { "parallel": isParallel(resources, distribution), "accumulate": compile.accumulate });
    let model;
    let planned = built;
    try {
        let divided;
        [planned, divided] = withPlan(built, compile.precision, resources, distribution);
        model = new Model(planned, resources, keptCompile(compile), divided);
    } catch (error) {
        // The layers are free again for another attempt (of the model as built again, where it was).
        planned.release();
        throw error;
    }
    return ready(model);
}

/**
 * A model of what model/build made (with `initial` and `training`, as readImported() gives them),
 * once it can run (for gw.precision.apply()).
 */
export function modelFrom(built, resources, compile, distribution = null) {
    const [planned, divided] = withPlan(built, compile.precision, resources, distribution);
    return ready(new Model(planned, resources, keptCompile(compile), divided));
}

// [built, distribution] of a Model: `built` with its precision plan, and its distribution on
// `resources`. Replicas in rounds by default divide every batch where the optimizer scales its
// losses, which rounds cannot (options.js), and the model is built again so.
function withPlan(built, precision, resources, distribution) {
    const precise = withPrecision(built, precision, { "parallel": isParallel(resources, distribution) });
    const divided = dividedWhereNeeded(distribution, { "lossScaled": precise.lossScaled });
    if (divided === distribution) {
        return [precise, distribution];
    }
    const parallel = isParallel(resources, divided);
    return [withPrecision(rebuiltAs(built, parallel), precision, { parallel }), divided];
}

// The model once it can run; a model whose steps another instance cannot compile is disposed.
async function ready(model) {
    try {
        await model[READY]();
    } catch (error) {
        await model.dispose();
        throw error;
    }
    return model;
}

// A model built again, its training step split (`parallel`) or not, with what reading a file or
// gw.precision gave it.
function rebuiltAs(built, parallel) {
    const read = ["incoming", "training", "notes", "initial"].filter((key) => built[key] !== undefined);
    return Object.assign(built.rebuild(parallel), Object.fromEntries(read.map((key) => [key, built[key]])));
}

/**
 * Imports a model saved with Model.export() (gw.model.import: `import` is a reserved word), from a
 * Uint8Array, a Blob, a ReadableStream or an async iterable of Uint8Arrays (a Node file stream is
 * one); its format told from its first bytes, or named by `format`. The file holds the graph that the layers,
 * losses and metrics made; the backward pass and the optimizer's update are built again, so the
 * loaded model trains as the saved one did. It needs none of the layer classes: a model of
 * custom layers loads without them.
 * - losses, lossWeights, metrics: replace the saved ones (new loss weights default to 1)
 * - optimizer: replaces the saved one. Needed to train a model whose optimizer could not be
 *              saved: a class of your own, or a learning rate given as a function. Without
 *              one, such a model predicts and evaluates but does not train.
 * - resources, compile, distribution: as for create()
 * A checkpoint (export with { optimizer: true }) resumes where it stopped: its masters,
 * optimizer state and training counters come back too. The file is checked before anything
 * is allocated for it.
 */
export async function importModel(source, options = {}) {
    requireOptions(options, ["losses", "metrics", "lossWeights", "optimizer", "resources", "compile", "distribution", "format", "shapes", "trainable", "files", "channels", "outputs"], "The options of model.import()");
    const compile = checkCompile(options.compile);
    let resources = await resourcesOf(options.resources, "model.import()");
    let distribution = checkDistribution(options.distribution, resources);
    const auto = distribution?.mode === "auto";
    let built = await readImported(source, options, { "parallel": auto ? false : isParallel(resources, distribution), "accumulate": compile.accumulate });
    if (auto) {
        // As model.create() decides (auto.js); built again where the mode chosen splits the
        // training step, with what reading the file gave it.
        try {
            ({ resources, distribution } = await chooseDistribution(built, resources));
        } catch (error) {
            built.incoming?.close();
            built.release();
            throw error;
        }
        const parallel = isParallel(resources, distribution);
        if (parallel) {
            built = rebuiltAs(built, parallel);
        }
    } else {
        // Rounds by default, but for an optimizer that accumulates gradients, which the file may
        // have given: every batch divided, as the split training step does (options.js).
        const divided = dividedWhereNeeded(distribution, { "accumulation": built.accumulation });
        if (divided !== distribution) {
            distribution = divided;
            const parallel = isParallel(resources, distribution);
            if (parallel) {
                built = rebuiltAs(built, parallel);
            }
        }
    }
    try {
        return await modelFrom(built, resources, compile, distribution);
    } finally {
        // A model that failed before reading its values gives the file up (once read, it is closed).
        built.incoming?.close();
    }
}
