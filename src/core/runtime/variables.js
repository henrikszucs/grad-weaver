// Holds the current values of a graph's variables between steps.

import { getDType, valuesFrom } from "../dtype.js";
import { formatShape, sizeOf } from "../graph/shape.js";
import { Random } from "../random.js";
import { Tensor } from "../tensor.js";

// The starting values of a variable: from its initializer, from fixed initial values, or zeros.
function initialValues(variable) {
    const size = sizeOf(variable.shape);
    let values;
    if (variable.initializer) {
        // Each variable draws from its own stream, named after it, so starting weights do not
        // depend on the order in which variables are created.
        values = variable.initializer.initialize([...variable.shape], new Random(variable.initializer.seed, variable.seedName));
    } else if (variable.initialValue !== null) {
        values = variable.initialValue;
    } else {
        values = new Float64Array(size);
    }
    if (values.length !== size) {
        throw new RangeError(`Variable "${variable.name}" has shape ${formatShape(variable.shape)}, but its initial value has ${values.length} elements.`);
    }
    return valuesFrom(values, variable.dtype);
}

export class VariableStore {
    #graph;
    #values = new Map();

    // Every variable starts from its initial value.
    constructor(graph) {
        this.#graph = graph;
        for (const variable of graph.variables.values()) {
            this.#values.set(variable.name, initialValues(variable));
        }
    }

    // The current values, not a copy: they must not be changed.
    get(name) {
        const variable = this.#graph.getVariable(name);
        if (!this.#values.has(name)) {
            // Declared after the store was created: it starts from its initial value too.
            this.#values.set(name, initialValues(variable));
        }
        return { "data": this.#values.get(name), "shape": variable.shape, "dtype": variable.dtype };
    }

    // Replaces a variable's values. `data` must already be in the variable's host representation.
    set(name, data) {
        const variable = this.#graph.getVariable(name);
        if (data.constructor !== getDType(variable.dtype).array || data.length !== sizeOf(variable.shape)) {
            throw new TypeError(`Value does not fit variable "${name}" (${variable.dtype}, shape ${formatShape(variable.shape)}).`);
        }
        this.#values.set(name, data);
    }

    // Puts a variable back to its initial value.
    reset(name) {
        this.#values.set(name, initialValues(this.#graph.getVariable(name)));
    }

    // A copy of a variable's current values as a tensor.
    tensor(name) {
        const { data, shape, dtype } = this.get(name);
        return new Tensor(data.slice(), [...shape], { dtype });
    }
}
