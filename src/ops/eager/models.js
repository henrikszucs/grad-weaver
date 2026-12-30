// The models a Computation names (its option `models`; docs/plans/done/2026-12-30-models-in-computations.md,
// docs/plans/done/2026-12-30-training-loops-over-models.md): what it reads of each, through MODEL_SIDE,
// which a model implements (model/computation-side.js), so that nothing here imports the model's
// modules; where a run of them goes, the models' primary resource; a run in every model's call
// queue; and the view of their stores that its step reads and writes.

import { JoinedVariables } from "../../core/runtime/variables/joined.js";

/** Internal: a model's side for a Computation, model[MODEL_SIDE]() (model/computation-side.js). */
export const MODEL_SIDE = Symbol("gradweaver.model.computation");

/** The sides of a Computation's option `models` (undefined for none), checked. */
export function sidesOf(models) {
    if (models === undefined) {
        return [];
    }
    if (!Array.isArray(models)) {
        throw new TypeError("\"models\" of a Computation must be an array of models, those its call() runs with ops.predict() and trains with ops.update().");
    }
    models.forEach((model, place) => {
        if (typeof model?.[MODEL_SIDE] !== "function") {
            throw new TypeError(`"models" of a Computation: models[${place}] is not a model (gw.model.create(), gw.model.import()).`);
        }
    });
    if (new Set(models).size !== models.length) {
        throw new TypeError("\"models\" of a Computation names a model twice.");
    }
    return models.map((model) => model[MODEL_SIDE]());
}

/**
 * The resource where a run of the models goes: where their weights are, each one's primary, the
 * same for all. Throws where a model was disposed, where it cannot be read on one resource, and
 * where the models' resources differ, or differ from `named`, the Computation's own.
 */
export function resourceOfModels(sides, named) {
    requireModels(sides);
    const resources = sides.map((side) => side.resource());
    const differs = resources.findIndex((resource) => resource !== resources[0]);
    if (differs !== -1) {
        throw new TypeError(`A Computation runs where its models' weights are, but models[0]'s are on resource "${resources[0]}" and models[${differs}]'s on "${resources[differs]}": a Computation's models are on one resource.`);
    }
    if (named !== undefined && named !== resources[0]) {
        throw new TypeError(`This Computation runs on resource "${named}", but its models' weights are on resource "${resources[0]}": a Computation with models runs where they are.`);
    }
    return resources[0];
}

/**
 * Runs `task` in the call queue of every model, as predict() runs: after the calls made on them
 * before; one that `writes` their variables alone, as fit() runs. Their queues are taken in one
 * order, the same for every run, so that two runs that name the same models never wait for each
 * other.
 */
export function inTurns(sides, task, writes = false) {
    const ordered = [...sides].sort((a, b) => a.order - b.order);
    const enter = (position) => (position === ordered.length ? task() : ordered[position].turn(() => enter(position + 1), writes));
    return enter(0);
}

/**
 * Resolves to { store, dispose() }: the view of the stores that a step's variables are read from
 * and written to, under the names that the model ops gave them (`reads`: [{ side, weights, prefix }],
 * one per model and choice of weights that the step reads).
 */
export async function storesOf(reads) {
    const made = [];
    try {
        for (const { side, weights, prefix } of reads) {
            requireLive(side);
            made.push([prefix, await side.storeOf(weights)]);
        }
    } catch (error) {
        made.forEach(([, read]) => read.dispose());
        throw error;
    }
    return {
        "store": new JoinedVariables(made.map(([prefix, read]) => [prefix, read.store])),
        "dispose": () => made.forEach(([, read]) => read.dispose())
    };
}

/** Throws where one of the models was disposed. */
export function requireModels(sides) {
    sides.forEach(requireLive);
}

// Throws where a model was disposed.
function requireLive(side) {
    if (side.disposed) {
        throw new TypeError("A model of this Computation was disposed: a Computation runs only while its models are there.");
    }
}
