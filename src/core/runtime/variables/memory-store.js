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

    // Every variable starts from its initial value, made (with its memory) when it is first
    // read, as in the other stores: one a file fills (place()) never makes it, and the state of
    // an optimizer that never runs takes no memory.
    constructor(graph, device) {
        this.#graph = graph;
        this.#device = device;
    }

    /** A store in which the named variables have values of their own (see VariableStore). */
    withOwn(names) {
        return new LocalVariables(this, new MemoryVariableStore(this.#graph, this.#device), names);
    }

    // The current values, not a copy: they must not be changed, and they are valid only until the
    // device's memory grows.
    get(name) {
        const variable = this.#graph.getVariable(name);
        if (!this.#entries.has(name)) {
            // Made before its memory is taken, so that a variable never has memory without values.
            const values = initialValues(variable);
            this.#arrayOf(name).set(values);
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
