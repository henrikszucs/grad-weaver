// The training step of a model with phases (build/phases.js) on a replica that trains alone: on
// one resource (single.js), or in rounds (distribution/rounds.js). Each phase's step runs in turn
// on the batch, with its optimizer's learning rate, the next phase seeing what the one before
// changed. On several resources that divide a batch, parallel.js runs the phases' split steps;
// sections run these in turn (sections/sections.js), or the split steps in parts (microbatches.js).

import { Tensor } from "../core/tensor/index.js";
import { LEARNING_RATE } from "./build/index.js";
import { valuesOf } from "./feeds.js";

/**
 * Starts every phase's step on a batch, in order, before it returns: `run(name, feeds, onBatch)`
 * runs a step of the replica (`onBatch`: whether it is fed the batch, `feeds`), and `rates` has a
 * learning rate per phase. With `apply`, a phase's step "apply" follows its training step
 * (gradient accumulation). With `inTurn`, a phase's step starts when the one before has run
 * (sections, whose stages are not queued on one device). Resolves to the sums of all phases:
 * each step's at its `positions` among the model's.
 */
export async function trainPhases(built, rates, feeds, run, { apply = false, inTurn = false } = {}) {
    const sums = [];
    const start = (phase, index) => {
        const rate = new Tensor([rates[index]], [], { "dtype": "float64" });
        const trained = run(`train:${index}`, { ...feeds, [LEARNING_RATE]: rate }, true).then(valuesOf).then((values) => {
            phase.positions.forEach((position, at) => {
                sums[position] = values[at];
            });
        });
        const applied = apply ? run(`apply:${index}`, { [LEARNING_RATE]: rate }, false) : null;
        return Promise.all([trained, applied]).finally(() => rate.dispose());
    };
    if (inTurn) {
        for (const [index, phase] of built.phases.entries()) {
            await start(phase, index);
        }
    } else {
        await Promise.all(built.phases.map(start));
    }
    return sums;
}
