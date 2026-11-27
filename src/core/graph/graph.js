// Graph IR: a hardware-neutral list of op nodes. See "Graph IR" and "Variables and state" in
// docs/plans/core-architecture.md.

import { getDType } from "../dtype.js";
import { getOp, resolveAttributes } from "../../ops/registry.js";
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
    constructor(name, shape, { dtype = "float32", trainable = true, initializer = null, initialValue = null, seedName = null } = {}) {
        if (typeof trainable !== "boolean") {
            throw new TypeError(`Variable "${name}": "trainable" must be true or false.`);
        }
        this.name = name;
        this.shape = validateShape(shape);
        this.dtype = getDType(dtype).name;
        this.trainable = trainable;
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

    addVariable(name, shape, options) {
        if (typeof name !== "string" || name === "") {
            throw new TypeError("A variable needs a non-empty name.");
        }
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
        if (inputs.length !== op.inputs.length) {
            throw new TypeError(`Op "${op.name}" takes ${op.inputs.length} input(s) (${op.inputs.join(", ")}), but got ${inputs.length}.`);
        }
        inputs.forEach((input, index) => {
            if (!(input instanceof SymbolicTensor) || input.graph !== this) {
                throw new TypeError(`Op "${op.name}": input "${op.inputs[index]}" is not a value of this graph.`);
            }
        });

        const resolved = resolveAttributes(op, attrs);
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
