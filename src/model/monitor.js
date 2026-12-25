// What fit() does with a value it watches, epoch after epoch (its options `earlyStopping` and
// `reduceOnPlateau`): stop once the value has not got better for a while, and end with the weights
// of the best epoch; or lower the learning rate. Both count afresh in every call of fit().

import { requireOptions } from "../core/options.js";
import { requireBoolean, requireNumber, requireRate } from "../optimizers/numbers.js";
import { keptWeights, putBack } from "./weights.js";

// The options that both helpers have.
const WATCHING = ["monitor", "mode", "patience", "minDelta"];

// How the value that `monitor` names is found in an epoch's { losses, metrics }: the losses times
// their weights, added up, or a metric by its name.
function watchedValue(built, monitor, what) {
    const { lossWeights, "metrics": { names } } = built.parts;
    if (monitor === "loss") {
        return ({ losses }) => losses.reduce((sum, loss, index) => sum + loss * lossWeights[index], 0);
    }
    const index = names.indexOf(monitor);
    if (index < 0) {
        throw new TypeError(`${what}: "monitor" must be "loss" or the name of one of the model's metrics (${names.map((name) => `"${name}"`).join(", ") || "it has none"}).`);
    }
    if (names.lastIndexOf(monitor) !== index) {
        throw new TypeError(`${what}: the model has several metrics named "${monitor}". Give them names of their own ("name").`);
    }
    return ({ metrics }) => metrics[index];
}

// Watches one value: whether an epoch's is the best so far, and whether it stalls, which it does
// when `patience` epochs in a row have not brought it further than `minDelta`.
class Watch {
    #valueOf;
    #sign;
    #patience;
    #minDelta;
    // Both with the sign that makes smaller better. NaN is never smaller, and infinity neither.
    #best = Infinity;
    #reference = Infinity;
    #waited = 0;

    constructor(built, { monitor = "loss", mode = monitor === "loss" ? "min" : undefined, patience, minDelta = 0 }, what) {
        this.#valueOf = watchedValue(built, monitor, what);
        if (mode !== "min" && mode !== "max") {
            throw new TypeError(`${what}: "mode" must be "min" or "max"${mode === undefined ? `: whether a smaller or a larger "${monitor}" is better` : ""}.`);
        }
        this.#sign = mode === "min" ? 1 : -1;
        this.#patience = requireNumber("patience", patience, (count) => Number.isInteger(count) && count > 0, "a positive integer, a number of epochs", what);
        this.#minDelta = requireNumber("minDelta", minDelta, (delta) => delta >= 0, "a non-negative number", what);
    }

    // Takes an epoch's { losses, metrics }: { best, stalled }.
    take(results) {
        // NaN and either infinity are never better (MonitorOptions.mode): as +Infinity, the worst.
        const given = this.#valueOf(results);
        const value = Number.isFinite(given) ? this.#sign * given : Infinity;
        const best = value < this.#best;
        if (best) {
            this.#best = value;
        }
        if (value < this.#reference - this.#minDelta) {
            this.#reference = value;
            this.#waited = 0;
            return { best, "stalled": false };
        }
        this.#waited++;
        const stalled = this.#waited >= this.#patience;
        if (stalled) {
            this.#waited = 0;
        }
        return { best, stalled };
    }
}

const NOTHING = { "epochEnd": () => false, "end": () => {} };

/**
 * The helper of fit()'s option `earlyStopping`, or one that does nothing without it:
 * - epochEnd(results): takes the results of an epoch that has finished, before the model changes
 *                      again; resolves to true if training should stop
 * - end():             puts the weights of the best epoch back, if there was one
 * The copy of the weights is on the host, and only made with `restoreBestWeights`.
 */
export function earlyStopping(built, runner, options) {
    if (options === undefined) {
        return NOTHING;
    }
    const what = "\"earlyStopping\"";
    const { restoreBestWeights = true, ...watching } = requireOptions(options, [...WATCHING, "restoreBestWeights"], what);
    requireBoolean("restoreBestWeights", restoreBestWeights);
    const watch = new Watch(built, watching, what);
    let kept = null;
    return {
        async epochEnd(results) {
            const { best, stalled } = watch.take(results);
            if (best && restoreBestWeights) {
                kept = null;   // let go of before the next is read: never two copies
                kept = await keptWeights(built, runner.variables);
            }
            return stalled;
        },
        end() {
            if (kept !== null) {
                putBack(runner.variables, kept);
                runner.weightsChanged();
            }
        }
    };
}

/**
 * The helper of fit()'s option `reduceOnPlateau`: epochEnd(results) multiplies the learning rate by
 * `factor` when the value stalls, but not to below `minLearningRate`.
 */
export function reduceOnPlateau(built, runner, options) {
    if (options === undefined) {
        return NOTHING;
    }
    const what = "\"reduceOnPlateau\"";
    const { factor = 0.1, minLearningRate = 0, patience = 10, ...watching } = requireOptions(options, [...WATCHING, "factor", "minLearningRate"], what);
    requireNumber("factor", factor, (value) => value > 0 && value < 1, "above 0 and below 1", what);
    requireRate("minLearningRate", minLearningRate);
    const watch = new Watch(built, { patience, ...watching }, what);
    return {
        epochEnd(results) {
            const { learningRate } = runner.counters;
            if (watch.take(results).stalled && learningRate > minLearningRate) {
                runner.scaleRate(Math.max(factor, minLearningRate / learningRate));
            }
        }
    };
}
