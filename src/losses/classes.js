// Class numbers as targets, for SparseSoftmaxCrossEntropy and SparseCategoricalAccuracy: the
// targets of an output of scores, and which scores they name. Everything is an exact comparison
// of integers, with no arithmetic: any class number is matched, and nothing is rounded.

// The targets of an output of scores [batch, ..., classes]: one class number per position,
// [batch, ...], as int32. `who` names the loss or metric in the message.
export function classNumbersOf(output, who) {
    if (output.shape.length < 2) {
        throw new RangeError(`${who} needs an output with an axis of classes, such as [batch, classes]; this output has only the batch axis.`);
    }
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

// True where a and b differ: where either is the greater (maximum of two bools is "or").
export function differs(ops, a, b) {
    return ops.maximum(ops.greater(a, b), ops.greater(b, a));
}

// bool [batch, ..., classes]: false at the class that each target names, true at every other
// class. A class number outside 0 to classes - 1 names none, so its positions are all true.
export function otherClasses(ops, targets, classes) {
    const numbers = ops.constant(Int32Array.from({ "length": classes }, (_, index) => index), [classes], "int32");
    return differs(ops, numbers, ops.reshape(targets, [...targets.shape, 1]));
}
