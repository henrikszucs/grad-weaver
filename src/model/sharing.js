// How a model's resources share its work, by the option `distribution`: on one resource a step
// runs there (single.js); on several, its batch is split among them (parallel.js), by their speed
// where the option asks for it (distribution/balanced.js), each trains whole batches and they
// average their weights now and then (distribution/rounds.js), or each holds a section of the
// model (distribution/sections/).

import { Balanced } from "./distribution/balanced.js";
import { inRounds } from "./distribution/options.js";
import { Rounds } from "./distribution/rounds.js";
import { Sections } from "./distribution/sections/sections.js";
import { Parallel } from "./parallel.js";
import { makeReplicas } from "./replicas.js";
import { Single } from "./single.js";

/**
 * { replicas, sharing } of a model on `resources` (the first is the primary): its replicas, and a
 * Single, a Parallel, a Balanced or a Sections, which holds the same array: replicas dropped from
 * it are dropped from both. `distribution` is the option, checked, or null. A model in sections is
 * divided and compiled by the sharing's ready(), which fills the array.
 */
export function shareAmong(built, resources, compile, distribution) {
    if (distribution?.mode === "sections") {
        if (built.accumulation > 1) {
            throw new TypeError("A model in sections (distribution \"sections\") cannot accumulate gradients yet: give its optimizer no \"accumulationSteps\".");
        }
        const replicas = [];
        return { replicas, "sharing": new Sections(built, replicas, resources, compile, distribution) };
    }
    const several = resources.length > 1;
    if (inRounds(resources, distribution)) {
        if (built.accumulation > 1) {
            throw new TypeError("A model trained in rounds (distribution \"syncEvery\") cannot accumulate gradients: give its optimizer no \"accumulationSteps\".");
        }
        if (built.lossScaled) {
            throw new TypeError("A model trained in rounds (distribution \"syncEvery\") cannot scale its losses yet: give its optimizer \"lossScale\": false, or divide every batch (\"syncEvery\": 1).");
        }
        const replicas = makeReplicas(built, resources, compile, { "alone": true });
        return { replicas, "sharing": new Rounds(built, replicas, distribution.syncEvery) };
    }
    const balanced = several && distribution?.mode === "replicas";
    const replicas = makeReplicas(built, resources, compile, { "equal": balanced });
    if (balanced) {
        return { replicas, "sharing": new Balanced(built, replicas, distribution, compile) };
    }
    return { replicas, "sharing": several ? new Parallel(built, replicas) : new Single(built, replicas) };
}
