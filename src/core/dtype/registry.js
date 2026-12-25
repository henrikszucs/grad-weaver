// The dtype registry: defining dtypes, looking them up by name (creating those whose name states
// their layout), listing them, and the dtype that a typed array implies. Dtypes are registered,
// not hard-coded, so that more can be added.

import { buildDType } from "./build.js";
import { definitionFromName } from "./names.js";

// name -> dtype, in the order they were defined.
const registry = new Map();

// Typed arrays whose dtype is implied when a Tensor is created without a "dtype" option: by
// the name of the array's type, and by its prototype, which is found faster.
const inferable = new Map();
const inferableByPrototype = new Map();

/**
 * Registers a dtype and returns it.
 *
 * Every dtype has a `name`. Then one of:
 * - a native dtype: `kind` ("bool", "int", "float"), `bits`, `array` (typed array constructor),
 *   optional `signed` (default true) and `infer` (a typed array of this type implies the dtype);
 * - a packed float: `format: { exponentBits, mantissaBits, infinity?, nan? }`, up to 32 bits;
 * - a packed integer: `kind: "int"`, `bits` (1 to 32), optional `signed`;
 * - a codebook: `levels`, the list of values the dtype can hold (any quantization scheme).
 *
 * The registered dtype has: name, kind, bits, signed, array (what kernels calculate in) and
 * `packed` (null for native dtypes; otherwise quantize/encode/decode, see core/packed/).
 */
export function defineDType(definition) {
    const name = definition?.name;
    if (typeof name !== "string" || name === "") {
        throw new TypeError("A dtype needs a non-empty name.");
    }
    if (registry.has(name)) {
        throw new Error(`Dtype "${name}" is already defined.`);
    }

    const dtype = buildDType(definition);
    registry.set(name, dtype);
    if (definition.infer && !dtype.packed) {
        // By the array's type name, so that arrays from another realm (an iframe, a worker)
        // and subclasses such as Node's Buffer are recognised too.
        inferable.set(dtype.array.name, dtype);
        inferableByPrototype.set(dtype.array.prototype, dtype);
    }
    return dtype;
}

// The layout names of the native floats are those dtypes, not packed ones beside them (which
// would saturate where the native type gives infinity). Without a Float16Array there is no
// native float16, and its layout name is a packed dtype like any other. And bfloat16's layout
// name is bfloat16, which the rules of ops, of plain numbers beside a tensor and of precision plans
// know by its name.
const NATIVE_LAYOUTS = new Map([["float16_e5m10_ieee", "float16"], ["float32_e8m23_ieee", "float32"], ["float16_e8m7_ieee", "bfloat16"]]);

function nativeOf(name) {
    return registry.get(NATIVE_LAYOUTS.get(name));
}

// Creates and registers a dtype from its name alone, if the name describes one.
function fromName(name) {
    const definition = definitionFromName(name);
    return definition && defineDType(definition);
}

// A dtype is given by its name, or by an object that carries the name (a gw.dtypes class).
function nameOf(dtype) {
    return typeof dtype === "object" && dtype !== null ? dtype.name : dtype;
}

// True for a registered dtype, and for a name that describes one. Asking registers nothing:
// the dtype is created when it is first used.
export function hasDType(dtype) {
    const name = nameOf(dtype);
    if (registry.has(name) || nativeOf(name)) {
        return true;
    }
    try {
        const definition = definitionFromName(name);
        return definition !== undefined && buildDType(definition) !== undefined;
    } catch {
        return false;
    }
}

export function getDType(nameOrObject) {
    const name = nameOf(nameOrObject);
    const dtype = registry.get(name) ?? nativeOf(name) ?? fromName(name);
    if (!dtype) {
        throw new TypeError(`Unknown dtype "${String(name)}". Known dtypes: ${[...registry.keys()].join(", ")}; also "int<bits>", "uint<bits>" and "float<bits>_e<exponent bits>m<mantissa bits>" with an optional "_ieee" or "_nan".`);
    }
    return dtype;
}

// Names of the dtypes registered so far: the built-in ones, those added with defineDType(),
// and those created from their name.
export function listDTypes() {
    return [...registry.keys()];
}

// The dtype a typed array implies, or undefined if there is none (e.g. BigInt64Array).
// A Uint8Array means "uint8"; for booleans, pass the dtype.
export function inferDType(values) {
    const prototype = values !== null && typeof values === "object" ? Object.getPrototypeOf(values) : null;
    return inferableByPrototype.get(prototype) ?? inferable.get(Object.prototype.toString.call(values).slice(8, -1));
}
