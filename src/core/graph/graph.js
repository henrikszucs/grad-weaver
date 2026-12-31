// Graph IR: a hardware-neutral list of op nodes. See "Graph IR" and "Variables and state" in
// docs/plans/2026-11-27-core-architecture.md.

import { getDType, scaledProblem } from "../dtype/index.js";
import { getOp } from "../../ops/registry.js";
import { resolveAttributes } from "../../ops/attributes.js";
import { validateShape } from "./shape.js";

// A value in the graph: it has a shape and a dtype, but no data.
export class SymbolicTensor {
    constructor(graph, node, index, shape, dtype) {
        this.graph = graph;
        this.node = node;
        this.index = index;
        this.shape = shape;
        this.dtype = dtype;
        Object.freeze(this);
    }
}

// A named tensor that persists between steps: a weight or other state.
export class Variable {
    /**
     * - dtype:       what the variable is used (and saved) in
     * - masterDType: what it is kept and trained in, if that is wider: master weights. Reads
     *                then round the master to `dtype` (see Graph.masterReads). Default: `dtype`.
     *                A float master of a signed integer `dtype` makes a scaled weight
     *                (core/dtype/scaled.js): codes with a scale per channel of its last axis.
     * - frozen:      true for a weight that is not trained only because its layer was frozen (or
     *                an import's `trainable` left it out): a model that nests this one may train
     *                it again (layers/nested/). Never with `trainable`.
     */
    constructor(name, shape, { dtype = "float32", masterDType = null, trainable = true, frozen = false, initializer = null, initialValue = null, seedName = null } = {}) {
        for (const [option, value] of [["trainable", trainable], ["frozen", frozen]]) {
            if (typeof value !== "boolean") {
                throw new TypeError(`Variable "${name}": "${option}" must be true or false.`);
            }
        }
        if (trainable && frozen) {
            throw new TypeError(`Variable "${name}": a frozen variable is not trainable.`);
        }
        this.name = name;
        this.shape = validateShape(shape);
        this.dtype = getDType(dtype).name;
        this.masterDType = masterDType === null ? this.dtype : getDType(masterDType).name;
        if (this.masterDType !== this.dtype && getDType(this.dtype).kind === "int" && getDType(this.masterDType).kind === "float") {
            const problem = scaledProblem(this.dtype, this.masterDType) ?? (this.shape.length < 2 ? "it needs two dimensions or more, for a scale per channel of its last axis" : null);
            if (problem !== null) {
                throw new TypeError(`Variable "${name}" of ${this.dtype} kept in ${this.masterDType} would be a scaled weight, but ${problem}.`);
            }
        } else if (this.masterDType !== this.dtype && (getDType(this.dtype).kind !== "float" || getDType(this.masterDType).kind !== "float")) {
            throw new TypeError(`Variable "${name}": master weights are for floats (and scaled weights, of a signed integer kept in a float), but the variable is ${this.dtype} and its master ${this.masterDType}.`);
        }
        this.trainable = trainable;
        this.frozen = frozen;
        // A variable starts from its initializer (see src/initializers/), else from
        // `initialValue` (a typed array or an array of numbers), else from zeros.
        this.initializer = initializer;
        this.initialValue = initialValue;
        // Names the random stream the initializer draws from. Default: the variable name.
        this.seedName = seedName ?? name;
        Object.freeze(this);
    }
}

export class Graph {
    // Nodes in the order they were added, which is a valid execution order: a node can only
    // use values that already exist.
    nodes = [];
    // name -> Variable
    variables = new Map();
    // name -> the SymbolicTensor of that graph input
    inputs = new Map();
    // Recorded on every node added while it is set: the name of the layer (or other part of
    // a model) that emits the nodes. Lets tools show which layer a node belongs to.
    scope = null;
    // Recorded on every node added while it is set: true for the ops that autodiff emits again to
    // work out an element-wise op's values for its gradient (core/compiler/autodiff.js), or that a
    // gradient rule emits to work out a value of the forward pass again (recompute()), which
    // buildProgram() keeps apart from the forward pass's.
    recomputing = false;

    /**
     * The value that `emit()` returns, its ops marked as worked out again for a gradient (see
     * `recomputing`): a gradient rule's own copy of a forward value, made in the backward pass's
     * kernel on a GPU rather than kept from the forward pass.
     */
    recompute(emit) {
        const before = this.recomputing;
        this.recomputing = true;
        try {
            return emit();
        } finally {
            this.recomputing = before;
        }
    }
    // True while an op's own arithmetic is emitted: its decomposition or its gradient rule
    // (core/graph/decomposition.js, core/compiler/autodiff.js). A plain number next to bfloat16 is
    // float32 there, as next to every packed float, so that the op calculates bfloat16 in float32
    // (ops/definitions/composite/activations.js); elsewhere it is bfloat16 (builder.js scalarDType()).
    opArithmetic = false;

    /** What `emit()` returns, emitted as an op's own arithmetic (see `opArithmetic`). */
    asOpArithmetic(emit) {
        const before = this.opArithmetic;
        this.opArithmetic = true;
        try {
            return emit();
        } finally {
            this.opArithmetic = before;
        }
    }
    // What the float sums of products made here without an `accumulate` of their own are added up
    // in (ops/definitions/linalg.js ACCUMULATE): null for the op's default, or "float32" (the
    // compile option `accumulate`, set where a model is built).
    accumulate = null;
    // What ops.read() gives for a variable with master weights: false (the default) for the
    // master rounded to the variable's dtype, which is what layers calculate with; true for
    // the master itself, which is what an optimizer updates.
    masterReads = false;
    // Renames the variables declared while it is set, (name) => the name declared: for the
    // optimizers of a model's phases, which each keep a state of their own (model/build/phases.js).
    variableName = null;
    // A bool scalar of the graph while it is set: ops.assign() then assigns the value where it is
    // true and the variable's own where it is false (the update of a step that loss scaling skips,
    // model/build/loss-scale.js).
    assignGuard = null;

    addVariable(given, shape, options) {
        if (typeof given !== "string" || given === "") {
            throw new TypeError("A variable needs a non-empty name.");
        }
        const name = this.variableName === null ? given : this.variableName(given);
        if (this.variables.has(name)) {
            throw new Error(`Variable "${name}" already exists.`);
        }
        const variable = new Variable(name, shape, options);
        this.variables.set(name, variable);
        return variable;
    }

    // Adds a node and returns its outputs (an array of SymbolicTensors). `version` selects an
    // older version of the op, for graphs that were saved with it; default: the newest.
    addNode(opName, inputs = [], attrs = {}, version = undefined) {
        const op = getOp(opName, version);
        if (op.variadic ? inputs.length === 0 : inputs.length !== op.inputs.length) {
            const expected = op.variadic ? "one or more inputs" : `${op.inputs.length} input(s) (${op.inputs.join(", ")})`;
            throw new TypeError(`Op "${op.name}" takes ${expected}, but got ${inputs.length}.`);
        }
        inputs.forEach((input, index) => {
            if (!(input instanceof SymbolicTensor) || input.graph !== this) {
                const name = op.variadic ? `${op.inputs[0]}[${index}]` : op.inputs[index];
                throw new TypeError(`Op "${op.name}": input "${name}" is not a value of this graph.`);
            }
        });

        const given = this.accumulate !== null && Object.hasOwn(op.attrs, "accumulate") && attrs.accumulate === undefined ? { ...attrs, "accumulate": this.accumulate } : attrs;
        const resolved = resolveAttributes(op, given);
        let shapes = op.shape(inputs.map((input) => input.shape), resolved, this);
        let dtypes = op.dtype(inputs.map((input) => input.dtype), resolved, this);
        if (op.outputs.length === 1) {
            shapes = [shapes];
            dtypes = [dtypes];
        }

        if (op.name === "input") {
            if (this.inputs.has(resolved.name)) {
                throw new Error(`Graph input "${resolved.name}" already exists.`);
            }
        }

        const node = {
            "id": this.nodes.length,
            "op": op.name,
            "version": op.version,
            "inputs": Object.freeze([...inputs]),
            "attrs": resolved,
            "scope": this.scope,
            "recomputed": this.recomputing,
            "outputs": null
        };
        node.outputs = Object.freeze(op.outputs.map((_, index) => new SymbolicTensor(
            this,
            node,
            index,
            validateShape(shapes[index], { "allowBatch": true }),
            getDType(dtypes[index]).name
        )));
        Object.freeze(node);
        this.nodes.push(node);

        if (op.name === "input") {
            this.inputs.set(resolved.name, node.outputs[0]);
        }
        return node.outputs;
    }

    // Looks a variable up by name, for shape rules and the interpreter.
    getVariable(name) {
        const variable = this.variables.get(name);
        if (!variable) {
            throw new Error(`Unknown variable "${name}".`);
        }
        return variable;
    }
}
