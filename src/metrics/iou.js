// MeanIoU: how well predicted regions cover the true ones, the usual metric of segmentation, where
// an image has a class per pixel.

import { ClassCounts, quotient } from "./class-counts.js";

/**
 * The mean over the classes of intersection over union: the positions where a class is both
 * predicted and true, over those where it is either, right / (predicted + actual - right), counted
 * over the whole epoch. A class that is neither predicted nor there is left out of the mean, as
 * Keras's; with none left, 0. Yes-or-no answers are two classes, "no" (the background) and "yes".
 */
export class MeanIoU extends ClassCounts {
    static typeName = "meanIoU";
    static className = "MeanIoU";
    static options = [];

    result(ops) {
        const right = ops.read(this.right);
        const union = ops.sub(ops.add(ops.read(this.predicted), ops.read(this.actual)), right);
        const present = ops.reduceSum(ops.cast(ops.greater(union, 0), "float64"));
        return quotient(ops, ops.reduceSum(quotient(ops, right, union)), present);
    }
}
