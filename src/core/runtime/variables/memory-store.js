// The variable store of a device that keeps variables in its own host memory (`holdsVariables`:
// "wasm"). Each variable is a region of the device's memory, which kernels read where it is, and
// which a new value is copied into. The typed array over a region is made again whenever the
// device's memory has grown (its `generation`), which makes the old one stale.

import { getDType } from "../../dtype/index.js";
import { sizeOf } from "../../graph/shape.js";
import { LocalVariables } from "./local.js";
import { initialValues, requireFit } from "./values.js";

export class MemoryVariableStore {
    #graph;
    #device;
    // name -> { region, type, length, data, generation }: the typed array `data` of `length`
    // elements of `type` over the region, made in the device generation `generation`.
    #entries = new Map();
    // set() copies what it is given into the variable's memory: a run gives it a value in memory
    // of the plan's own as it is, without a copy of its own first (finishHostPlan() in
    // ../executable/host-run.js).
    copiesOnSet = true;

    // Every variable (or every one named in `names`) starts from its initial value.
    constructor(graph, device, names = graph.variables.keys()) {
        this.#graph = graph;
        this.#device = device;
        try {
            for (const name of names) {
                this.#arrayOf(name).set(initialValues(graph.getVariable(name)));
            }
        } catch (error) {
            // Out of memory, say: what was allocated goes back.
            this.dispose();
            throw error;
        }
    }

    /** A store in which the named variables have values of their own (see VariableStore). */
    withOwn(names) {
        return new LocalVariables(this, new MemoryVariableStore(this.#graph, this.#device, names), names);
    }

    // The current values, not a copy: they must not be changed, and they are valid only until the
    // device's memory grows.
    get(name) {
        const variable = this.#graph.getVariable(name);
        if (!this.#entries.has(name)) {
            // Declared after the store was created: it starts from its initial value too.
            this.#arrayOf(name).set(initialValues(variable));
        }
        return { "data": this.#arrayOf(name), "shape": variable.shape, "dtype": variable.masterDType };
    }

    // Copies new values into a variable. `data` must be in the variable's host representation.
    set(name, data) {
        requireFit(this.#graph.getVariable(name), data);
        this.#arrayOf(name).set(data);
    }

    // As set(): the values are copied into the device's memory, and the caller lets them go
    // (see DeviceVariableStore.place()).
    place(name, data) {
        this.set(name, data);
    }

    // A copy of a variable's current values, which training does not change (for saving).
    hostData(name) {
        return this.get(name).data.slice();
    }

    // Gives the variables' memory back to the device.
    dispose() {
        for (const { region } of this.#entries.values()) {
            this.#device.free(region);
        }
        this.#entries.clear();
    }

    // The typed array over a variable's region, allocated on first use, and made again after the
    // device's memory has grown.
    #arrayOf(name) {
        let entry = this.#entries.get(name);
        if (entry === undefined) {
            const variable = this.#graph.getVariable(name);
            const { array } = getDType(variable.masterDType);
            const length = sizeOf(variable.shape);
            entry = { "region": this.#device.allocate(length * array.BYTES_PER_ELEMENT), "type": array, length, "data": null, "generation": null };
            this.#entries.set(name, entry);
        }
        const { generation } = this.#device;
        if (entry.generation !== generation) {
            entry.data = this.#device.arrayOf(entry.region, entry.type, entry.length);
            entry.generation = generation;
        }
        return entry.data;
    }
}
