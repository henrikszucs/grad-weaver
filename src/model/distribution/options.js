// The `distribution` option of gw.model.create() and import() (src/types/model.d.ts), checked.

import { requireOptions } from "../../core/options.js";

// The dtypes gradients may travel in (distribution { gradientDType }).
const GRADIENT_DTYPES = ["float16", "bfloat16", "fp8_e4m3", "fp8_e5m2"];

const MODES = ["replicas", "sections", "auto"];
// The options of each mode, beside `mode`.
const OPTIONS = { "replicas": ["shares", "onLost", "syncEvery", "gradientDType"], "sections": ["layers", "batch", "microbatches"], "auto": [] };

function checkShares(shares, resources) {
    if (shares === "speed" || shares === "equal") {
        return shares;
    }
    if (!Array.isArray(shares) || !shares.every((share) => Number.isFinite(share) && share >= 0) || !shares.some((share) => share > 0)) {
        throw new TypeError("\"distribution.shares\" must be \"speed\", \"equal\" or an array of numbers of 0 or more, not all 0.");
    }
    if (shares.length !== resources.length) {
        throw new RangeError(`"distribution.shares" needs a number per resource: ${resources.length}, not ${shares.length}.`);
    }
    return [...shares];
}

function checkLayers(layers, resources) {
    if (layers === null || typeof layers !== "object" || Array.isArray(layers)) {
        throw new TypeError("\"distribution.layers\" must be an object: layer name -> resource id.");
    }
    for (const [name, resource] of Object.entries(layers)) {
        if (!resources.includes(resource)) {
            throw new RangeError(`"distribution.layers" puts layer "${name}" on "${String(resource)}", which is not one of the model's resources: ${resources.join(", ")}.`);
        }
    }
    return { ...layers };
}

/**
 * The option as given, for a model on `resources`: null without one, else { mode, shares, onLost,
 * syncEvery } or { mode, layers, batch, microbatches }, with the defaults.
 */
export function checkDistribution(given, resources) {
    if (given === undefined || given === null) {
        return null;
    }
    const { mode, ...options } = typeof given === "string" ? { "mode": given } : requireOptions(given, ["mode", ...Object.values(OPTIONS).flat()], "\"distribution\"");
    if (!MODES.includes(mode)) {
        throw new TypeError(`"distribution" must be ${MODES.slice(0, -1).map((each) => `"${each}"`).join(", ")} or "${MODES.at(-1)}", or an object with that "mode".`);
    }
    requireOptions(options, OPTIONS[mode], `"distribution" with the mode "${mode}"`);
    // Decided by model.create() (auto.js).
    if (mode === "auto") {
        return { mode };
    }
    if (mode === "replicas") {
        const { onLost = "continue", syncEvery = 1, gradientDType = null } = options;
        if (gradientDType !== null && !GRADIENT_DTYPES.includes(gradientDType)) {
            throw new TypeError(`"distribution.gradientDType" must be ${GRADIENT_DTYPES.map((dtype) => `"${dtype}"`).join(", ")}.`);
        }
        if (onLost !== "continue" && onLost !== "error") {
            throw new TypeError("\"distribution.onLost\" must be \"continue\" or \"error\".");
        }
        if (syncEvery !== "auto" && !(Number.isSafeInteger(syncEvery) && syncEvery >= 1)) {
            throw new TypeError("\"distribution.syncEvery\" must be a whole number above 0, or \"auto\".");
        }
        if (syncEvery !== 1 && options.shares !== undefined) {
            throw new TypeError("\"distribution.shares\" divides a batch, which rounds (\"syncEvery\") do not: each resource trains whole batches.");
        }
        return { mode, "shares": checkShares(options.shares ?? "speed", resources), onLost, syncEvery, gradientDType };
    }
    const { layers = {}, batch = 32, microbatches = 1 } = options;
    if (!Number.isSafeInteger(batch) || batch < 1) {
        throw new TypeError("\"distribution.batch\" must be a whole number above 0.");
    }
    if (microbatches !== "auto" && !(Number.isSafeInteger(microbatches) && microbatches >= 1)) {
        throw new TypeError("\"distribution.microbatches\" must be a whole number above 0, or \"auto\".");
    }
    // "auto": four parts a section, which keeps each busy for most of a step.
    return { mode, "layers": checkLayers(layers, resources), batch, "microbatches": microbatches === "auto" ? 4 * resources.length : microbatches };
}

/** True where training on several resources trains each batch on all of them in rounds. */
export const inRounds = (resources, distribution) => resources.length > 1 && distribution?.mode === "replicas" && distribution.syncEvery !== 1;

/** True where a model's training step is split in two (model/build/split.js): on several
 * resources, but in rounds; in sections, with microbatches. */
export function isParallel(resources, distribution) {
    if (distribution?.mode === "sections") {
        return resources.length > 1 && distribution.microbatches > 1;
    }
    if (resources.length < 2 || inRounds(resources, distribution)) {
        return false;
    }
    // Carried through the build to the split step (build/split.js), which rounds them.
    return distribution?.gradientDType ? { "gradientDType": distribution.gradientDType } : true;
}

/**
 * A model's checked option for the same model on `resources` (gw.precision.apply()): what it says
 * about resources that are not among them is left to the library again.
 */
export function distributionFor(distribution, resources) {
    if (Array.isArray(distribution?.shares) && distribution.shares.length !== resources.length) {
        return { ...distribution, "shares": "speed" };
    }
    if (distribution?.mode === "sections") {
        const layers = Object.entries(distribution.layers).filter(([, resource]) => resources.includes(resource));
        return { ...distribution, "layers": Object.fromEntries(layers) };
    }
    return distribution;
}
