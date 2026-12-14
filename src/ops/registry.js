// Op registry. An op says *what* is computed: inputs, attributes, and the rules for the shape
// and dtype of its outputs. *How* it is computed is a kernel's job (see src/ops/reference/).
// The types of attributes, and how a node's are checked, are in attributes.js.
// See "Op registry" in docs/plans/2026-11-27-core-architecture.md.

import { ATTRIBUTE_TYPES } from "./attributes.js";


// name -> (version -> op)
const registry = new Map();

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
 * - shape(inputShapes, attrs, graph): output shape (an array of shapes unless there is exactly
 *   one output)
 * - dtype(inputDTypes, attrs, graph): output dtype name (an array unless there is exactly one
 *   output)
 * - grad(ops, inputs, outputs, outputGradients, attrs): emits the ops for the gradient of each
 *   input (null where none flows). It may use the op's inputs and outputs, nothing from inside.
 *   A composite op's rule may return null instead: the op is then differentiated through its
 *   decomposition, as one without a rule is (for the shapes where its own rule does not pay).
 * - decompose(ops, inputs, attrs): for a composite op, emits the simpler ops it is made of and
 *   returns its output (an array of them for several). The decomposition is what the op
 *   computes: the interpreter runs it, and a backend without a kernel of its own for the op
 *   runs it instead (see core/compiler/program/lower.js). A kernel of its own must give
 *   what the decomposition gives: bit for bit on the "js" backend, within its precision on a
 *   GPU. A composite op without `grad` is differentiated through its decomposition.
 * - kernelInputs(inputDTypes, outputDType, inputShapes): for a composite op, true if its kernels
 *   take inputs of these dtypes and shapes (whose batch dimension is not known yet). Default:
 *   every input has the result's dtype. Elsewhere it is lowered.
 * - upgrade(ops, inputs, attrs): for a version that a newer one replaced, kept so that graphs
 *   saved with it still load: emits what it computes with the ops of today (the builder's, their
 *   newest versions) and returns its output (an array of them for several), of the same shapes
 *   and dtypes. Loading a model puts that in place of each of its nodes (model/build/upgrade.js),
 *   as ONNX's version converters do; a version without one loads but cannot run.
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
        kernelInputs = null,
        upgrade = null
    } = definition;

    if (typeof name !== "string" || name === "") {
        throw new TypeError("An op needs a non-empty name.");
    }
    if (!Number.isInteger(version) || version < 1) {
        throw new TypeError(`Op "${name}": version must be a positive integer.`);
    }
    if (typeof shape !== "function" || typeof dtype !== "function") {
        throw new TypeError(`Op "${name}": "shape" and "dtype" rules are required.`);
    }
    if (decompose !== null && typeof decompose !== "function") {
        throw new TypeError(`Op "${name}": "decompose" must be a function.`);
    }
    if (upgrade !== null && typeof upgrade !== "function") {
        throw new TypeError(`Op "${name}": "upgrade" must be a function.`);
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
        kernelInputs,
        upgrade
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
 * Kernels, generated code and simplifications are written for the newest version of an op, and look
 * it up by name alone. A model saved with an older version loads with each such node upgraded
 * (`upgrade` above); a node of a version without an upgrade loads but cannot run: this throws for
 * it, before anything runs. See "Compatibility" in docs/plans/2026-11-27-core-architecture.md.
 */
export function requireCurrentVersion(node) {
    const newest = getOp(node.op);
    if (node.version !== newest.version) {
        throw new Error(`The graph uses version ${node.version} of op "${node.op}", which cannot run: this version of GradWeaver runs version ${newest.version}, and version ${node.version} has no upgrade to it.`);
    }
}

// True if an op of this name is defined (in any version): one that getOp() gives, not an op of
// several outputs, whose parts are the ops (hasSeveral()).
export function hasOp(name) {
    return registry.has(name);
}

// Ops of several outputs (ops/several.js): name -> the names of their parts, an op per output.
const severals = new Map();

/** Records an op of several outputs, whose parts are ops of the registry already. */
export function defineSeveral(name, parts) {
    severals.set(name, Object.freeze([...parts]));
}

/** True if an op of several outputs has this name. */
export function hasSeveral(name) {
    return severals.has(name);
}

/** The ops of several outputs: [name, parts]. */
export function listSeverals() {
    return [...severals];
}

// Every op's name and versions: [name, [versions]], for a remote peer's handshake.
export function listOpVersions() {
    return [...registry].map(([name, versions]) => [name, [...versions.keys()]]);
}

// The newest version of every op.
export function listOps() {
    return [...registry.keys()].map((name) => getOp(name));
}
