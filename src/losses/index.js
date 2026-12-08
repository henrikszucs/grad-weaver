// Public gw.losses: the Loss base class (loss.js), the cross-entropies (cross-entropy.js) and the
// regression losses (regression.js). A loss is written in ops, like a layer, so it runs on every
// backend.

export { BinaryCrossEntropy, SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy } from "./cross-entropy.js";
export { Loss } from "./loss.js";
export {
    CosineSimilarity, Huber, LogCosh, MeanAbsoluteError, MeanAbsolutePercentageError, MeanSquaredError, MeanSquaredLogarithmicError, Poisson
} from "./regression.js";
