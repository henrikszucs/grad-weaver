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
    return valuesFrom(values, variable.masterDType);
}

export class VariableStore {
    #graph;
    #values = new Map();

    // Every variable (or every one named in `names`) starts from its initial value.
    constructor(graph, names = graph.variables.keys()) {
        this.#graph = graph;
        for (const name of names) {
            this.#values.set(name, initialValues(graph.getVariable(name)));
        }
    }

    /**
     * A store in which the named variables have values of their own, starting from their
     * initial values. Every other variable is this store's: reading or setting it there
     * reads or sets it here. A model gives every pass over a dataset one, for the metric
     * accumulators, so that passes that overlap (an evaluation started from a callback of
     * fit()) each count only their own batches.
     */
    withOwn(names) {
        return new LocalVariables(this, new VariableStore(this.#graph, names), names);
    }

    // The current values, not a copy: they must not be changed.
    get(name) {
        const variable = this.#graph.getVariable(name);
        if (!this.#values.has(name)) {
            // Declared after the store was created: it starts from its initial value too.
            this.#values.set(name, initialValues(variable));
        }
        return { "data": this.#values.get(name), "shape": variable.shape, "dtype": variable.masterDType };
    }

    // Replaces a variable's values. `data` must already be in the variable's host representation.
    set(name, data) {
        requireFit(this.#graph.getVariable(name), data);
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

    // Host memory needs nothing freed; see DeviceVariableStore.dispose().
    dispose() {}
}

// Checks that `data` is in a variable's host representation.
function requireFit(variable, data) {
    if (data.constructor !== getDType(variable.masterDType).array || data.length !== sizeOf(variable.shape)) {
        throw new TypeError(`Value does not fit variable "${variable.name}" (${variable.masterDType}, shape ${formatShape(variable.shape)}).`);
    }
}

/**
 * The variables of a graph that runs on a device with memory of its own (a GPU). A value lives
 * on the host, on the device, or on both, and is moved to the side that asks for it:
 * deviceData() uploads, which costs little; hostData() reads it back, which waits for the
 * device. Setting a value on one side makes the other side's copy stale.
 *
 * Values start on the host (initializers run there, so starting weights are the same on every
 * device). The device's copies are freed by dispose().
 */
export class DeviceVariableStore {
    #graph;
    #device;
    // name -> { variable, host: values or null, buffer: device buffer or null, onDevice, version }
    #entries = new Map();

    constructor(graph, device, names = graph.variables.keys()) {
        this.#graph = graph;
        this.#device = device;
        for (const name of names) {
            this.#entry(name);
        }
    }

    // See VariableStore.withOwn().
    withOwn(names) {
        return new LocalVariables(this, new DeviceVariableStore(this.#graph, this.#device, names), names);
    }

    #entry(name) {
        let entry = this.#entries.get(name);
        if (!entry) {
            // Declared after the store was created: it starts from its initial value too.
            const variable = this.#graph.getVariable(name);
            entry = { variable, "host": initialValues(variable), "buffer": null, "onDevice": false, "version": 0 };
            this.#entries.set(name, entry);
        }
        return entry;
    }

    #bufferOf(entry) {
        entry.buffer ??= this.#device.allocate(this.#device.byteLength(entry.variable.masterDType, sizeOf(entry.variable.shape)));
        return entry.buffer;
    }

    // The current values on the host, reading them from the device if only it has them.
    // They must not be changed.
    async hostData(name) {
        const entry = this.#entry(name);
        if (entry.host !== null) {
            return entry.host;
        }
        const { version, variable } = entry;
        const reading = this.#device.read(entry.buffer, variable.masterDType, sizeOf(variable.shape));
        await this.#device.submit();
        const values = await reading;
        // Kept only if nothing set the variable meanwhile.
        if (entry.version === version) {
            entry.host = values;
        }
        return values;
    }

    // The device buffer that holds the current values, uploading them if only the host has them.
    deviceData(name) {
        const entry = this.#entry(name);
        if (!entry.onDevice) {
            this.#device.write(this.#bufferOf(entry), entry.host, entry.variable.masterDType);
            entry.onDevice = true;
        }
        return entry.buffer;
    }

    // Replaces a variable's values with host values in its host representation.
    setHost(name, data) {
        const entry = this.#entry(name);
        requireFit(entry.variable, data);
        entry.host = data;
        entry.onDevice = false;
        entry.version++;
    }

    // Replaces a variable's values with those of a device buffer (copied on the device's queue).
    // The buffer must not be the variable's own.
    setDevice(name, buffer) {
        const entry = this.#entry(name);
        const own = this.#bufferOf(entry);
        this.#device.copy(buffer, own, this.#device.byteLength(entry.variable.masterDType, sizeOf(entry.variable.shape)));
        entry.host = null;
        entry.onDevice = true;
        entry.version++;
    }

    // The current values if the host has them; see hostData() otherwise.
    get(name) {
        const entry = this.#entry(name);
        if (entry.host === null) {
            throw new Error(`The values of variable "${name}" are on the device; read them with hostData().`);
        }
        return { "data": entry.host, "shape": entry.variable.shape, "dtype": entry.variable.masterDType };
    }

    set(name, data) {
        this.setHost(name, data);
    }

    reset(name) {
        this.setHost(name, initialValues(this.#entry(name).variable));
    }

    // Frees the device's copies. The store cannot be used afterwards.
    dispose() {
        for (const entry of this.#entries.values()) {
            if (entry.buffer) {
                this.#device.free(entry.buffer);
                entry.buffer = null;
            }
        }
        this.#entries.clear();
    }
}

// See VariableStore.withOwn(). Has the methods of the store it was made from, except withOwn().
class LocalVariables {
    #shared;
    #own;
    #names;

    constructor(shared, own, names) {
        this.#shared = shared;
        this.#own = own;
        this.#names = new Set(names);
    }

    #storeOf(name) {
        return this.#names.has(name) ? this.#own : this.#shared;
    }

    get(name) {
        return this.#storeOf(name).get(name);
    }

    set(name, data) {
        this.#storeOf(name).set(name, data);
    }

    reset(name) {
        this.#storeOf(name).reset(name);
    }

    tensor(name) {
        return this.#storeOf(name).tensor(name);
    }

    hostData(name) {
        return this.#storeOf(name).hostData(name);
    }

    deviceData(name) {
        return this.#storeOf(name).deviceData(name);
    }

    setHost(name, data) {
        this.#storeOf(name).setHost(name, data);
    }

    setDevice(name, buffer) {
        this.#storeOf(name).setDevice(name, buffer);
    }

    // Frees only what this store holds of its own: the shared variables stay.
    dispose() {
        this.#own.dispose();
    }
}
