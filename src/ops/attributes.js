// Op attributes: the types an op can declare its attributes with, and resolveAttributes(), which
// fills in the defaults of one node's attributes and checks them. See "Op registry" in
// docs/plans/2026-11-27-core-architecture.md.

import { getDType, hasDType, isTypedArray, numberArrayType } from "../core/dtype/index.js";
import { isBatch } from "../core/graph/batch.js";

const isInteger = Number.isInteger;

// Attribute types and their checks. Attributes are declared so they can be validated, and later
// saved and hashed.
export const ATTRIBUTE_TYPES = {
    "int": (value) => isInteger(value),
    "number": (value) => typeof value === "number" && Number.isFinite(value),
    "bool": (value) => typeof value === "boolean",
    "string": (value) => typeof value === "string",
    "dtype": (value) => hasDType(value),
    "ints": (value) => Array.isArray(value) && value.every(isInteger),
    "shape": (value) => Array.isArray(value) && value.every((d) => isBatch(d) || (isInteger(d) && d >= 0)),
    "values": isTypedArray
};

// Fills in defaults and checks the attributes of one node.
export function resolveAttributes(op, given = {}) {
    for (const name of Object.keys(given)) {
        if (!Object.hasOwn(op.attrs, name)) {
            throw new TypeError(`Op "${op.name}" has no attribute "${name}".`);
        }
    }
    const resolved = {};
    for (const [name, spec] of Object.entries(op.attrs)) {
        let value = given[name];
        if (value === undefined) {
            if (!Object.hasOwn(spec, "default")) {
                throw new TypeError(`Op "${op.name}": attribute "${name}" is required.`);
            }
            value = spec.default;
        }
        // null means "not set", and only an attribute whose default is null can be left unset.
        const unset = value === null && Object.hasOwn(spec, "default") && spec.default === null;
        if (!unset && (value === null || !ATTRIBUTE_TYPES[spec.type](value))) {
            throw new TypeError(`Op "${op.name}": attribute "${name}" must be of type ${spec.type}${spec.type === "number" ? " (a finite one)" : ""}.`);
        }
        if (spec.type === "dtype" && value !== null) {
            // A dtype may be given as an object; graphs store its name.
            resolved[name] = getDType(value).name;
        } else if (spec.type === "values" && value !== null && op.name !== "constant") {
            // A copy, so that the graph cannot change after it was built, in a type a graph can be
            // saved with (a constant's values are its builder's copy already).
            const type = numberArrayType(value);
            if (type === null) {
                throw new TypeError(`Op "${op.name}": attribute "${name}" must be a typed array of numbers, not a ${value.constructor.name}.`);
            }
            resolved[name] = new type(value);
        } else {
            resolved[name] = Array.isArray(value) ? Object.freeze([...value]) : value;
        }
    }
    return Object.freeze(resolved);
}
