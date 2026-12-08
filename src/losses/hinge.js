// The hinge losses, as Keras's, of maximum-margin classifiers (support vector machines): of
// yes-or-no answers (Hinge, and SquaredHinge, smooth where the margin is reached) and of one class
// out of several (CategoricalHinge). Each takes the output as it is, scores of any size, and is 0
// where the right answer leads by a margin of 1.

import { requireClassAxis } from "./classes.js";
import { inFloats, Loss, perSample } from "./loss.js";

// max(1 - y ŷ, 0) for targets of -1 (no) and 1 (yes), and of 0 taken as -1, each on its own.
function shortfall(yTrue, yPred, ops) {
    const targets = inFloats(yTrue, ops);
    const signs = ops.select(ops.equal(targets, 0), -1, targets);
    return ops.relu(ops.sub(1, ops.mul(signs, inFloats(yPred, ops))));
}

/**
 * The hinge loss of yes-or-no answers: max(1 - y ŷ, 0) for targets y of -1 and 1, 0 where the
 * score has the target's sign and is at least 1 in size. A target of 0 is taken as -1, so that
 * targets of 0 and 1 serve too. Several values per sample give their mean.
 */
export class Hinge extends Loss {
    static typeName = "hinge";
    static className = "Hinge";
    static options = [];

    call(yTrue, yPred, ops) {
        return perSample(shortfall(yTrue, yPred, ops), ops);
    }
}

/**
 * Hinge's loss squared: max(1 - y ŷ, 0)², whose gradient falls to 0 smoothly as the margin is
 * reached. Targets as Hinge's.
 */
export class SquaredHinge extends Loss {
    static typeName = "squaredHinge";
    static className = "SquaredHinge";
    static options = [];

    call(yTrue, yPred, ops) {
        const losses = shortfall(yTrue, yPred, ops);
        return perSample(ops.mul(losses, losses), ops);
    }
}

/**
 * The hinge loss for picking one class out of several, as Keras's: max(0, n - p + 1), where for
 * one-hot targets y, p = Σ y ŷ is the true class's score and n = max (1 - y) ŷ the highest of the
 * others' and 0 (the true class's place counts as 0). The loss is 0 where the true class's score
 * is at least 1 and leads every other by 1. The output gives a score per class along its last
 * axis; one with more axes than [batch, classes] gives the mean over its positions.
 */
export class CategoricalHinge extends Loss {
    static typeName = "categoricalHinge";
    static className = "CategoricalHinge";
    static options = [];

    call(yTrue, yPred, ops) {
        requireClassAxis(yPred, `Loss "${this.name}"`);
        const targets = inFloats(yTrue, ops);
        const scores = inFloats(yPred, ops);
        const right = ops.reduceSum(ops.mul(targets, scores), [-1]);
        const wrong = ops.reduceMax(ops.mul(ops.sub(1, targets), scores), [-1]);
        return perSample(ops.relu(ops.add(ops.sub(wrong, right), 1)), ops);
    }
}
