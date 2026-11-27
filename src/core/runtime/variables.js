// Holds the current values of a graph's variables between steps.

import { getDType, valuesFrom } from "../dtype.js";
import { formatShape, sizeOf } from "../graph/shape.js";
import { Tensor } from "../tensor.js";

export class VariableStore {
    #graph;
    #values = new Map();

    // Every variable starts from its initial value, or from zeros.
    constructor(graph) {
        this.#graph = graph;
        for (const variable of graph.variables.values()) {
            const size = sizeOf(variable.shape);
            if (variable.initialValue === null) {
                this.#values.set(variable.name, new (getDType(variable.dtype).array)(size));
                continue;
            }
            if (variable.initialValue.length !== size) {
                throw new RangeError(`Variable "${variable.name}" has shape ${formatShape(variable.shape)}, but its initial value has ${variable.initialValue.length} elements.`);
            }
            this.#values.set(variable.name, valuesFrom(variable.initialValue, variable.dtype));
        }
    }

    // The current values, not a copy: they must not be changed.
    get(name) {
        const variable = this.#graph.getVariable(name);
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

    // A copy of a variable's current values as a tensor.
    tensor(name) {
        const { data, shape, dtype } = this.get(name);
        return new Tensor(data.slice(), [...shape], { dtype });
    }
}
