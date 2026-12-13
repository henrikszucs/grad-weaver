// The variable store of a device with memory of its own (a GPU): holds the current values of a
// graph's variables between steps, on the host, the device or both. An executable on such a
// device reads and assigns its variables through it (see ../executable/device-run.js).

import { sizeOf } from "../../graph/shape.js";
import { LocalVariables } from "./local.js";
import { initialValues, requireFit } from "./values.js";

/**
 * The variables of a graph that runs on a device with memory of its own (a GPU). A value lives
 * on the host, on the device, or on both, and is moved to the side that asks for it:
 * deviceData() uploads, which costs little; hostData() reads it back, which waits for the
 * device. Setting a value on one side makes the other side's copy stale.
 *
 * Values start on the host (initializers run there, so starting weights are the same on every
 * device), made when a variable is first used: a model that a file fills (place()) never makes
 * the starting values it would replace. The device's copies are freed by dispose().
 */
export class DeviceVariableStore {
    #graph;
    #device;
    // name -> { variable, host, buffer: device buffer or null, onDevice, version }; host: the
    // values on the host, null where only the device has them, undefined until the starting
    // values are first needed
    #entries = new Map();

    constructor(graph, device, names = graph.variables.keys()) {
        this.#graph = graph;
        this.#device = device;
        for (const name of names) {
            this.#slot(name);
        }
    }

    // See VariableStore.withOwn().
    withOwn(names) {
        return new LocalVariables(this, new DeviceVariableStore(this.#graph, this.#device, names), names);
    }

    #entry(name) {
        let entry = this.#entries.get(name);
        if (!entry) {
            // Declared after the store was created too: it starts from its initial value.
            entry = { "variable": this.#graph.getVariable(name), "host": undefined, "buffer": null, "onDevice": false, "version": 0 };
            this.#entries.set(name, entry);
        }
        if (entry.host === undefined) {
            entry.host = initialValues(entry.variable);
        }
        return entry;
    }

    // An entry without its starting values made, for what replaces them.
    #slot(name) {
        if (!this.#entries.has(name)) {
            this.#entries.set(name, { "variable": this.#graph.getVariable(name), "host": undefined, "buffer": null, "onDevice": false, "version": 0 });
        }
        return this.#entries.get(name);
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
        const entry = this.#slot(name);
        requireFit(entry.variable, data);
        entry.host = data;
        entry.onDevice = false;
        entry.version++;
    }

    // Replaces a variable's values with those of a device buffer, copied on the device's queue,
    // or with what the variable's own buffer holds now, where a step wrote it in place.
    setDevice(name, buffer) {
        const entry = this.#slot(name);
        const own = this.#bufferOf(entry);
        // A value computed in place is in the variable's buffer already (executable/in-place.js).
        if (buffer !== own) {
            this.#device.copy(buffer, own, this.#device.byteLength(entry.variable.masterDType, sizeOf(entry.variable.shape)));
        }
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

    // Replaces a variable's values with host values and puts them on the device at once, keeping
    // no host copy: what a file's weights are given with (import(), importWeights()), so that the
    // host holds one tensor of them at a time.
    place(name, data) {
        const entry = this.#slot(name);
        requireFit(entry.variable, data);
        this.#device.write(this.#bufferOf(entry), data, entry.variable.masterDType);
        entry.host = null;
        entry.onDevice = true;
        entry.version++;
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
