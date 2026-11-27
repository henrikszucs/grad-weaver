// Data type registry. Dtypes are registered, not hard-coded, so that more can be added later
// (see "Data types" in docs/plans/core-architecture.md). Built in: float32, int32, bool.

const registry = new Map();

// Promotion order of the kinds: mixing two kinds gives the later one.
const KIND_ORDER = ["bool", "int", "float"];

// Typed arrays whose dtype can be inferred when a Tensor is created without a "dtype" option.
const inferable = new Map();

/**
 * Registers a dtype.
 * - name:  unique name, e.g. "float32"
 * - kind:  "bool", "int" or "float"
 * - bits:  bits per element
 * - array: typed array constructor used as the host representation
 * - infer: true if a typed array of this type implies this dtype
 */
export function defineDType(definition) {
    const { name, kind, bits, array, infer = false } = definition;
    if (typeof name !== "string" || name === "") {
        throw new TypeError("A dtype needs a non-empty name.");
    }
    if (registry.has(name)) {
        throw new Error(`Dtype "${name}" is already defined.`);
    }
    if (!KIND_ORDER.includes(kind)) {
        throw new TypeError(`Dtype "${name}": kind must be one of ${KIND_ORDER.join(", ")}.`);
    }
    if (!Number.isInteger(bits) || bits <= 0) {
        throw new TypeError(`Dtype "${name}": bits must be a positive integer.`);
    }
    if (typeof array !== "function" || typeof array.BYTES_PER_ELEMENT !== "number") {
        throw new TypeError(`Dtype "${name}": array must be a typed array constructor.`);
    }
    const dtype = Object.freeze({ name, kind, bits, array });
    registry.set(name, dtype);
    if (infer) {
        inferable.set(array, dtype);
    }
    return dtype;
}

export function hasDType(name) {
    return registry.has(name);
}

export function getDType(name) {
    const dtype = registry.get(name);
    if (!dtype) {
        throw new TypeError(`Unknown dtype "${String(name)}". Known dtypes: ${[...registry.keys()].join(", ")}.`);
    }
    return dtype;
}

// The dtype a typed array implies, or undefined if it is ambiguous (e.g. Uint8Array).
export function inferDType(values) {
    return inferable.get(values.constructor);
}

// The dtype that can hold values of both dtypes.
export function promote(a, b) {
    const first = getDType(a);
    const second = getDType(b);
    const order = KIND_ORDER.indexOf(first.kind) - KIND_ORDER.indexOf(second.kind);
    if (order !== 0) {
        return order > 0 ? first.name : second.name;
    }
    return first.bits >= second.bits ? first.name : second.name;
}

// Converts values to another dtype. Always returns a new typed array.
export function castValues(values, to) {
    const target = getDType(to);
    if (target.kind === "bool") {
        // Anything that is not zero is true (NaN included).
        const result = new target.array(values.length);
        for (let i = 0; i < values.length; i++) {
            result[i] = values[i] !== 0 ? 1 : 0;
        }
        return result;
    }
    // Typed array conversion truncates floats towards zero for integer targets.
    return new target.array(values);
}

// Copies a typed array or an array of numbers into the host representation of a dtype.
export function valuesFrom(data, dtype) {
    const target = getDType(dtype);
    return target.kind === "bool" ? castValues(data, dtype) : new target.array(data);
}

defineDType({ "name": "float32", "kind": "float", "bits": 32, "array": Float32Array, "infer": true });
defineDType({ "name": "int32", "kind": "int", "bits": 32, "array": Int32Array, "infer": true });
// One byte per value, 0 or 1. Not inferred: a Uint8Array could also mean 8-bit integers.
defineDType({ "name": "bool", "kind": "bool", "bits": 8, "array": Uint8Array });
