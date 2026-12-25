// The cosine schedules, as Keras's: CosineDecay (half a cosine from the rate down to a share of
// it, after a linear warmup if asked) and CosineDecayRestarts (the same, started again in
// periods that grow by tMul, each cosine mMul times as high as the one before).

import { requireNumber, requirePositive, requireRate } from "../numbers.js";
import { LearningRateSchedule } from "./schedule.js";

// From `rate` along half a cosine to alpha · rate, `done` of the way; the cosine (not the floor)
// times `height`.
const cosine = (rate, done, alpha, height = 1) => rate * ((1 - alpha) * height * 0.5 * (1 + Math.cos(Math.PI * done)) + alpha);

/**
 * initialLearningRate along half a cosine to alpha · initialLearningRate in decaySteps steps, then
 * alpha · initialLearningRate. With warmupTarget, first from initialLearningRate in a line to
 * warmupTarget in warmupSteps steps, and the cosine then starts from warmupTarget, as Keras's
 * CosineDecay.
 */
export class CosineDecay extends LearningRateSchedule {
    static typeName = "cosineDecay";
    static className = "CosineDecay";
    static options = ["initialLearningRate", "decaySteps", "alpha", "warmupTarget", "warmupSteps"];

    constructor(options = {}) {
        super(options);
        const { initialLearningRate, decaySteps, alpha = 0, warmupTarget, warmupSteps = 0 } = options;
        this.initialLearningRate = requireRate("initialLearningRate", initialLearningRate);
        this.decaySteps = requirePositive("decaySteps", decaySteps);
        this.alpha = requireRate("alpha", alpha);
        this.warmupTarget = warmupTarget === undefined ? undefined : requireRate("warmupTarget", warmupTarget);
        this.warmupSteps = requireRate("warmupSteps", warmupSteps);
        if (this.warmupSteps > 0 && warmupTarget === undefined) {
            throw new TypeError("CosineDecay: \"warmupSteps\" needs a \"warmupTarget\", the rate the warmup rises to.");
        }
    }

    rateAt(step) {
        const { initialLearningRate, decaySteps, alpha, warmupTarget, warmupSteps } = this;
        if (warmupTarget === undefined) {
            return cosine(initialLearningRate, Math.min(step, decaySteps) / decaySteps, alpha);
        }
        const at = Math.min(step, warmupSteps + decaySteps);
        if (at < warmupSteps) {
            return (warmupTarget - initialLearningRate) * (at / warmupSteps) + initialLearningRate;
        }
        return cosine(warmupTarget, (at - warmupSteps) / decaySteps, alpha);
    }

    settings() {
        const { initialLearningRate, decaySteps, alpha, warmupTarget, warmupSteps } = this;
        return { initialLearningRate, decaySteps, alpha, ...(warmupTarget === undefined ? {} : { warmupTarget }), warmupSteps };
    }
}

/**
 * CosineDecay over firstDecaySteps, then again from the top over periods tMul times as long as
 * the one before, each cosine mMul times as high as the one before, all down to the same
 * alpha · initialLearningRate (SGDR, Loshchilov & Hutter 2017), as Keras's CosineDecayRestarts.
 */
export class CosineDecayRestarts extends LearningRateSchedule {
    static typeName = "cosineDecayRestarts";
    static className = "CosineDecayRestarts";
    static options = ["initialLearningRate", "firstDecaySteps", "tMul", "mMul", "alpha"];

    constructor(options = {}) {
        super(options);
        const { initialLearningRate, firstDecaySteps, tMul = 2, mMul = 1, alpha = 0 } = options;
        this.initialLearningRate = requireRate("initialLearningRate", initialLearningRate);
        this.firstDecaySteps = requirePositive("firstDecaySteps", firstDecaySteps);
        // Shorter periods (below 1) would add up to a finite number of steps, after which there
        // is no rate.
        this.tMul = requireNumber("tMul", tMul, (factor) => factor >= 1, "a number of at least 1");
        this.mMul = requireRate("mMul", mMul);
        this.alpha = requireRate("alpha", alpha);
    }

    rateAt(step) {
        const { initialLearningRate, firstDecaySteps, tMul, mMul, alpha } = this;
        let done = step / firstDecaySteps;
        let restarts;
        if (tMul === 1) {
            restarts = Math.floor(done);
            done -= restarts;
        } else {
            // The periods before are 1, tMul, tMul², ... first periods long: restart i begins
            // after (1 − tMul^i) / (1 − tMul) of them. At a period's start the logarithm can
            // round to the period before (13.1875 first periods, for a tMul of 1.5), where Keras's
            // gives the end of that period, and so can the powers of a tMul that binary does not
            // hold (1.1): the count is corrected against the starts, which a step reaches up to
            // that rounding (1e-10 of it, far less than a step).
            const start = (restart) => (1 - tMul ** restart) / (1 - tMul);
            const reached = (restart) => start(restart) <= done * (1 + 1e-10);
            restarts = Math.floor(Math.log(1 - done * (1 - tMul)) / Math.log(tMul));
            if (reached(restarts + 1)) {
                restarts += 1;
            } else if (!reached(restarts)) {
                restarts -= 1;
            }
            done = Math.max(0, (done - start(restarts)) / tMul ** restarts);
        }
        return cosine(initialLearningRate, done, alpha, mMul ** restarts);
    }

    settings() {
        const { initialLearningRate, firstDecaySteps, tMul, mMul, alpha } = this;
        return { initialLearningRate, firstDecaySteps, tMul, mMul, alpha };
    }
}
