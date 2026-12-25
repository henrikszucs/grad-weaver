// AdamW: Adam with a weight decay of 0.004 by default (0.01 in form "pytorch", torch.optim.AdamW's).
// The decay is every optimizer's (Optimizer's decayed()), decoupled from the gradient in both
// forms; the update and the state are Adam's, so a checkpoint holds the same variables as Adam's,
// and a model file names it "adamw" with its weightDecay, as before every optimizer had one.

import { Adam } from "./adam.js";

/**
 * AdamW (Loshchilov & Hutter 2019), as in Keras and torch.optim: Adam, where in every step each
 * trained variable first decays, w <- w - learningRate * weightDecay * w, and then gets Adam's
 * update. The decay is decoupled from the gradient: it does not pass through Adam's averages, so
 * it shrinks every weight by the same share of its value, however large its gradients are.
 */
export class AdamW extends Adam {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adamw";
    static className = "AdamW";
    static options = [];
    static defaultWeightDecay = 0.004;
    static pytorchDefaults = { ...Adam.pytorchDefaults, "weightDecay": 0.01 };
    static pytorchDecoupled = true;
}
