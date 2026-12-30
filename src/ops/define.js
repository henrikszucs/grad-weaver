// Public gw.ops.define(): an op of the user's own (see "Op registry" in
// docs/plans/2026-11-27-core-architecture.md), which the op builder then has as a method,
// ops.<name>(...inputs, ...positional attributes), for layers, losses and metrics. It is either
// - composite: defined by the ops it is made of (`decompose`), which is what it computes, and
//   what every backend runs where it has no kernel of its own for it; or
// - primitive: computed by a reference kernel in JavaScript (`reference`), which is what it
//   computes. The interpreter runs it, and so do the "js" and "wasm" backends, as its general
//   kernel; a GPU runs it with a kernel registered for it (gw.backend.registerKernel()), or on the
//   host where compile.fallback names a "js" resource.
// Built-in ops go through the same registry (registry.js), with options that stay internal.

import { registerReferenceKernel } from "../backend/js/kernels/reference.js";
import { defineOp, hasOp, hasSeveral } from "./registry.js";
import { defineReferenceKernel } from "./reference/index.js";
import { defineOfSeveral } from "./several.js";

// What a definition may hold. Everything else of the registry (variadic inputs, element-wise and
// pass-through ops, scalars, kernel inputs) stays internal.
const FIELDS = ["name", "version", "inputs", "outputs", "attrs", "args", "shape", "dtype", "grad", "decompose", "reference"];

// The op builder's own methods (core/graph/builder.js), which no op can be named after: those of
// the ops it builds itself, and `split`, `gradients` and the model ops `predict`, `weights`, `loss`
// and `update` (a Computation's, ops/eager/gradients.js and model-ops.js), which are no ops, so
// that only this list keeps an op of that name from being hidden by them.
const BUILDER = new Set(["input", "constant", "read", "assign", "split", "gradients", "predict", "weights", "loss", "update"]);

// An op's name is its method of the op builder: an identifier.
const IDENTIFIER = /^[A-Za-z_$][\w$]*$/;

function requireNames(op, field, names) {
    if (!Array.isArray(names) || !names.every((name) => typeof name === "string" && name !== "")) {
        throw new TypeError(`Op "${op}": "${field}" must be an array of names.`);
    }
}

/**
 * Defines an op of the user's own. See the declarations (ops.OpDefinition) for the fields; the
 * registry checks the rest (version, shape and dtype rules, attribute types, positional
 * arguments). An op is defined once in a process.
 */
export function define(definition) {
    if (definition === null || typeof definition !== "object") {
        throw new TypeError("ops.define() takes an op's definition, an object.");
    }
    const { name, inputs = [], outputs = ["output"], grad = null, decompose = null, reference = null } = definition;
    if (typeof name !== "string" || !IDENTIFIER.test(name)) {
        throw new TypeError(`An op's name must be an identifier (letters, digits, "_" and "$", not starting with a digit), its method of the op builder: ops.${String(name)}(...).`);
    }
    if (name in Object.prototype || BUILDER.has(name)) {
        throw new TypeError(`"${name}" cannot name an op: the op builder has a method of that name.`);
    }
    for (const field of Object.keys(definition)) {
        if (!FIELDS.includes(field)) {
            throw new TypeError(`Op "${name}": unknown field "${field}". An op's definition has ${FIELDS.join(", ")}.`);
        }
    }
    if (hasOp(name) || hasSeveral(name)) {
        throw new Error(`There is already an op named "${name}". An op is defined once: where what it computes changes, raise its version.`);
    }
    requireNames(name, "inputs", inputs);
    requireNames(name, "outputs", outputs);
    if (outputs.length === 0 || new Set(outputs).size !== outputs.length) {
        throw new TypeError(`Op "${name}": "outputs" must name one output or more, each once.`);
    }
    if (typeof definition.shape !== "function" || typeof definition.dtype !== "function") {
        throw new TypeError(`Op "${name}": "shape" and "dtype" rules are required.`);
    }
    if ((decompose === null) === (reference === null)) {
        throw new TypeError(`Op "${name}" needs "decompose" (a composite op, made of other ops) or "reference" (a primitive op, computed by a kernel in JavaScript), and not both.`);
    }
    for (const [field, value] of [["grad", grad], ["decompose", decompose], ["reference", reference]]) {
        if (value !== null && typeof value !== "function") {
            throw new TypeError(`Op "${name}": "${field}" must be a function.`);
        }
    }
    const fields = Object.fromEntries(FIELDS.filter((field) => field !== "reference" && definition[field] !== undefined).map((field) => [field, definition[field]]));
    // Several outputs: an op per output (several.js).
    if (outputs.length > 1) {
        const parts = defineOfSeveral({ ...fields, outputs }, reference);
        if (reference !== null) {
            parts.forEach((part) => registerReferenceKernel(part));
        }
        return;
    }
    defineOp(fields);
    if (reference !== null) {
        defineReferenceKernel(name, reference);
        registerReferenceKernel(name);
    }
}
