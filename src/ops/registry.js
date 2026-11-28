// Op registry. An op says *what* is computed: inputs, attributes, and the rules for the shape
// and dtype of its outputs. *How* it is computed is a kernel's job (see src/ops/reference/).
// See "Op registry" in docs/plans/core-architecture.md.

import { BATCH } from "../core/graph/batch.js";
import { getDType, hasDType, isTypedArray } from "../core/dtype.js";

// name -> (version -> op)
const registry = new Map();

const isInteger = Number.isInteger;

// Attribute types and their checks. Attributes are declared so they can be validated, and later
// saved and hashed.
const ATTRIBUTE_TYPES = {
    "int": (value) => isInteger(value),
    "number": (value) => typeof value === "number" && Number.isFinite(value),
    "bool": (value) => typeof value === "boolean",
    "string": (value) => typeof value === "string",
    "dtype": (value) => hasDType(value),
    "ints": (value) => Array.isArray(value) && value.every(isInteger),
    "shape": (value) => Array.isArray(value) && value.every((d) => d === BATCH || (isInteger(d) && d >= 0)),
    "values": isTypedArray
};

/**
 * Defines an op.
 * - name, version
 * - inputs:   names of the tensor inputs
 * - variadic: true if the op takes any number (at least one) of inputs of one kind, named by
 *             its single entry in `inputs` (concat). The builder takes them as an array.
 * - outputs:  names of the outputs (default: one, "output")
 * - attrs:    name -> { type, default? }. Without a default the attribute is required.
 *             A default of null means "optional, not set".
 * - args:     attribute names that the op builder accepts as positional arguments after the inputs
 * - scalars:  true if the builder turns plain numbers passed as inputs into constants
 * - elementwise: true if each output element depends only on the matching input elements
 * - passthrough: true if the result has the same elements in the same order as the first
 *             input (reshape, stopGradient), so that it can share the input's memory
 * - shape(inputShapes, attrs, graph): output shape (an array of shapes unless there is exactly one output)
 * - dtype(inputDTypes, attrs, graph): output dtype name (an array unless there is exactly one output)
 * - grad(ops, inputs, outputs, outputGradients, attrs): emits the ops for the gradient of each
 *   input (null where none flows). It may use the op's inputs and outputs, nothing from inside.
 * - decompose(ops, inputs, attrs): for a composite op, emits the simpler ops it is made of and
 *   returns its output (an array of them for several). The decomposition is what the op
 *   computes: the interpreter runs it, and a backend without a kernel of its own for the op
 *   runs it instead (see "lowering" in core/compiler/program.js). A composite op without
 *   `grad` is differentiated through its decomposition.
 * - kernelInputs(inputDTypes, outputDType): for a composite op, true if its kernels take inputs
 *   of these dtypes. Default: every input has the result's dtype. Elsewhere it is lowered.
 */
export function defineOp(definition) {
    const {
        name,
        version = 1,
        inputs = [],
        variadic = false,
        outputs = ["output"],
        attrs = {},
        args = [],
        scalars = false,
        elementwise = false,
        passthrough = false,
        shape,
        dtype,
        grad = null,
        decompose = null,
        kernelInputs = null
    } = definition;

    if (typeof name !== "string" || name === "") {
        throw new TypeError("An op needs a non-empty name.");
    }
    if (!isInteger(version) || version < 1) {
        throw new TypeError(`Op "${name}": version must be a positive integer.`);
    }
    if (typeof shape !== "function" || typeof dtype !== "function") {
        throw new TypeError(`Op "${name}": "shape" and "dtype" rules are required.`);
    }
    if (decompose !== null && typeof decompose !== "function") {
        throw new TypeError(`Op "${name}": "decompose" must be a function.`);
    }
    if (variadic && inputs.length !== 1) {
        throw new TypeError(`Op "${name}": a variadic op names its inputs once.`);
    }
    for (const [attribute, spec] of Object.entries(attrs)) {
        if (!Object.hasOwn(ATTRIBUTE_TYPES, spec.type)) {
            throw new TypeError(`Op "${name}": attribute "${attribute}" has unknown type "${spec.type}".`);
        }
    }
    for (const attribute of args) {
        if (!Object.hasOwn(attrs, attribute)) {
            throw new TypeError(`Op "${name}": positional argument "${attribute}" is not a declared attribute.`);
        }
    }

    const versions = registry.get(name) ?? new Map();
    if (versions.has(version)) {
        throw new Error(`Op "${name}" version ${version} is already defined.`);
    }
    const op = Object.freeze({
        name,
        version,
        "inputs": Object.freeze([...inputs]),
        "variadic": Boolean(variadic),
        "outputs": Object.freeze([...outputs]),
        "attrs": Object.freeze({ ...attrs }),
        "args": Object.freeze([...args]),
        scalars,
        elementwise,
        passthrough,
        shape,
        dtype,
        grad,
        decompose,
        kernelInputs
    });
    versions.set(version, op);
    registry.set(name, versions);
    return op;
}

// Returns the given version of an op, or its newest version.
export function getOp(name, version) {
    const versions = registry.get(name);
    if (!versions) {
        throw new Error(`Unknown op "${name}".`);
    }
    const op = versions.get(version ?? Math.max(...versions.keys()));
    if (!op) {
        throw new Error(`Op "${name}" has no version ${version}; this version of GradWeaver has version(s) ${[...versions.keys()].join(", ")}.`);
    }
    return op;
}

/**
 * Kernels, generated code and simplifications are written for the newest version of an op,
 * and look it up by name alone. A graph saved with an older version loads, but its nodes of
 * that version cannot run: this throws for them, before anything runs. (Upgrading them with
 * registered adapters is planned; see "Compatibility" in docs/plans/core-architecture.md.)
 */
export function requireCurrentVersion(node) {
    const newest = getOp(node.op);
    if (node.version !== newest.version) {
        throw new Error(`The graph uses version ${node.version} of op "${node.op}", which cannot run: this version of GradWeaver runs version ${newest.version}. Upgrading graphs saved with older op versions is not implemented yet.`);
    }
}

// The newest version of every op.
export function listOps() {
    return [...registry.keys()].map((name) => getOp(name));
}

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
            throw new TypeError(`Op "${op.name}": attribute "${name}" must be of type ${spec.type}.`);
        }
        if (spec.type === "dtype" && value !== null) {
            // A dtype may be given as an object; graphs store its name.
            resolved[name] = getDType(value).name;
        } else {
            resolved[name] = Array.isArray(value) ? Object.freeze([...value]) : value;
        }
    }
    return Object.freeze(resolved);
}
