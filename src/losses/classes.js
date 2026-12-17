// Classes, for the losses and metrics of picking one class out of several: the axis of classes
// that their outputs need, and class numbers as targets (SparseSoftmaxCrossEntropy,
// SparseSoftmaxFocalCrossEntropy, SparseCategoricalAccuracy): the targets of an output of scores,
// which scores they name, the value of the class named, and the positions of an ignored class.
// Everything is an exact comparison of integers, with no arithmetic: any class number is matched,
// and nothing is rounded.

import { sameShape } from "../core/graph/shape.js";
import { differsFrom } from "../layers/mask.js";

// An output of scores or probabilities needs an axis of classes, its last, beside the batch.
// `who` names the loss or metric in the message.
export function requireClassAxis(output, who) {
    if (output.shape.length < 2) {
        throw new RangeError(`${who} needs an output with an axis of classes, such as [batch, classes]; this output has only the batch axis.`);
    }
}

// The targets of an output of scores [batch, ..., classes]: one class number per position,
// [batch, ...], as int32.
export function classNumbersOf(output, who) {
    requireClassAxis(output, who);
    return { "shape": output.shape.slice(0, -1), "dtype": "int32" };
}

// The ignoreClass option: a class number whose positions do not count, or null.
export function ignoreClassOf(options, who) {
    const { ignoreClass = null } = options;
    if (ignoreClass !== null && !(Number.isInteger(ignoreClass) && ignoreClass >= -(2 ** 31) && ignoreClass < 2 ** 31)) {
        throw new TypeError(`${who}: "ignoreClass" must be a whole number that int32 holds, or null.`);
    }
    return ignoreClass;
}

// bool [batch, ..., classes]: false at the class that each target names, true at every other
// class. A class number outside 0 to classes - 1 names none, so its positions are all true.
// Compared exactly, as the padding mask compares (differsFrom() in layers/mask.js).
export function otherClasses(ops, targets, classes) {
    const numbers = ops.constant(Int32Array.from({ "length": classes }, (_, index) => index), [classes], "int32");
    return differsFrom(ops, numbers, ops.reshape(targets, [...targets.shape, 1]));
}

// The value of the class each target names, [batch, ...], from `values` [batch, ..., classes]
// (log-probabilities): every other class's set to 0, and added up; 0 where none is named. The op
// classValue where `values` are the targets' shape and the classes (a GPU reads the one value);
// the same arithmetic where they broadcast (a constant of each class's weight).
export const ofNamedClass = (ops, targets, values) => (sameShape(values.shape.slice(0, -1), targets.shape)
    ? ops.classValue(values, targets)
    : ops.reduceSum(ops.select(otherClasses(ops, targets, values.shape.at(-1)), 0, values), [-1]));

// The losses of positions [batch, ...], with those whose target is `ignoreClass` set to 0 (none
// with an ignoreClass of null).
export const withoutIgnored = (ops, losses, targets, ignoreClass) => (ignoreClass === null ? losses : ops.select(differsFrom(ops, targets, ignoreClass), losses, 0));
