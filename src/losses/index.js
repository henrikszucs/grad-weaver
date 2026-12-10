// Public gw.losses: the Loss base class (loss.js), the cross-entropies and the KL divergence
// (cross-entropy.js), the focal cross-entropies (focal.js), the hinges (hinge.js), the regression
// losses (regression.js) and the losses of overlap (segmentation.js); weights.js holds the bases of
// those with weights per class. A loss is written in ops, like a layer, so it runs on every backend.

export { BinaryCrossEntropy, KLDivergence, SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy } from "./cross-entropy.js";
export { BinaryFocalCrossEntropy, SoftmaxFocalCrossEntropy, SparseSoftmaxFocalCrossEntropy } from "./focal.js";
export { CategoricalHinge, Hinge, SquaredHinge } from "./hinge.js";
export { Loss } from "./loss.js";
export {
    CosineSimilarity, Huber, LogCosh, MeanAbsoluteError, MeanAbsolutePercentageError, MeanSquaredError, MeanSquaredLogarithmicError, Poisson
} from "./regression.js";
export { Dice, Tversky } from "./segmentation.js";
