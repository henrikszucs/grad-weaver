// The variable store of host memory: holds the current values of a graph's variables between
// steps. Interpreter runs and executables on host-memory devices ("js") use it.

import { Tensor } from "../../tensor/index.js";
import { LocalVariables } from "./local.js";
import { initialValues, requireFit } from "./values.js";

export class VariableStore {
    #graph;
    #values = new Map();

    // Every variable starts from its initial value, made when it is first read, so that one a file
    // fills (place()) never makes it. (`names` is what withOwn() gives its own store.)
    constructor(graph) {
        this.#graph = graph;
    }

    /**
     * A store in which the named variables have values of their own, starting from their
     * initial values. Every other variable is this store's: reading or setting it there
     * reads or sets it here. A model gives every pass over a dataset one, for the metric
     * accumulators, so that passes that overlap (an evaluation started from a callback of
     * fit()) each count only their own batches.
     */
    withOwn(names) {
        return new LocalVariables(this, new VariableStore(this.#graph), names);
    }

    // The current values, not a copy: they must not be changed.
    get(name) {
        const variable = this.#graph.getVariable(name);
        if (!this.#values.has(name)) {
            this.#values.set(name, initialValues(variable));
        }
        return { "data": this.#values.get(name), "shape": variable.shape, "dtype": variable.masterDType };
    }

    // Replaces a variable's values. `data` must already be in the variable's host representation.
    set(name, data) {
        requireFit(this.#graph.getVariable(name), data);
        this.#values.set(name, data);
    }

    // As set(): host memory is where the values are kept (see DeviceVariableStore.place()).
    place(name, data) {
        this.set(name, data);
    }

    // The current values on the host, as every kind of store gives them (a device's reads them
    // back, and resolves to them): not a copy, they must not be changed.
    hostData(name) {
        return this.get(name).data;
    }

    // A copy of a variable's current values as a tensor.
    tensor(name) {
        const { data, shape, dtype } = this.get(name);
        return new Tensor(data.slice(), [...shape], { dtype });
    }

    // Host memory needs nothing freed; see DeviceVariableStore.dispose().
    dispose() {}
}
