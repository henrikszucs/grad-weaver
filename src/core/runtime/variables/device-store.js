// The variable store of a device with memory of its own (a GPU): holds the current values of a
// graph's variables between steps, on the host, the device or both. An executable on such a
// device reads and assigns its variables through it (see ../executable/device-run.js). Where the
// device packs a variable (`device.packed`: WebGPU's int8 and int4 that are not trained), its
// buffer holds it packed, and a step is given a buffer of its values that lives as long as the step.

import { assignedVariables } from "../../graph/assigned.js";
import { sizeOf } from "../../graph/shape.js";
import { LocalVariables } from "./local.js";
import { newStamp, restamp, retire } from "./stamps.js";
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
    // name -> { variable, host, buffer: device buffer or null, onDevice, stamp, bits }; host: the
    // values on the host, null where only the device has them, undefined until the starting
    // values are first needed; stamp: that of its value (stamps.js); bits: those of a packed
    // variable, else null
    #entries = new Map();
    // The buffers of unpacked values given to the step that runs now (releaseUnpacked()).
    #unpacked = [];
    // True where variables start on the device, with no starting values: a step writes each before
    // anything reads it (the store of kept values, executable/kept-values.js).
    #blank;

    constructor(graph, device, names = graph.variables.keys(), { blank = false } = {}) {
        this.#graph = graph;
        this.#device = device;
        this.#blank = blank;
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
            entry = this.#made(name);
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
            this.#entries.set(name, this.#made(name));
        }
        return this.#entries.get(name);
    }

    // A new entry: its values on the host, made when first needed, or blank on the device.
    #made(name) {
        return { "variable": this.#graph.getVariable(name), "host": this.#blank ? null : undefined, "buffer": null, "onDevice": this.#blank, "stamp": newStamp() };
    }

    // The bits of a packed variable, or null.
    #bits(entry) {
        // A variable that a step of the graph assigns is held plain, as the plans read it.
        entry.bits ??= (assignedVariables(this.#graph).has(entry.variable.name) ? null : this.#device.packed?.bitsOf(entry.variable)) ?? null;
        return entry.bits;
    }

    #bufferOf(entry) {
        const count = sizeOf(entry.variable.shape);
        const bits = this.#bits(entry);
        entry.buffer ??= this.#device.allocate(bits ? this.#device.packed.byteLength(count, bits) : this.#device.byteLength(entry.variable.masterDType, count));
        return entry.buffer;
    }

    // Writes host values into a variable's buffer, packed where it is.
    #write(entry, data) {
        const bits = this.#bits(entry);
        if (bits) {
            this.#device.packed.write(this.#bufferOf(entry), data, bits);
        } else {
            this.#device.write(this.#bufferOf(entry), data, entry.variable.masterDType);
        }
    }

    // The current values on the host, reading them from the device if only it has them.
    // They must not be changed.
    async hostData(name) {
        const entry = this.#entry(name);
        if (entry.host !== null) {
            return entry.host;
        }
        const { stamp, variable } = entry;
        const reading = this.#bits(entry) ? this.#device.packed.read(entry.buffer, variable.masterDType, sizeOf(variable.shape), entry.bits) : this.#device.read(entry.buffer, variable.masterDType, sizeOf(variable.shape));
        await this.#device.submit();
        const values = await reading;
        // Kept only if nothing set the variable meanwhile.
        if (entry.stamp === stamp) {
            entry.host = values;
        }
        return values;
    }

    // The device buffer that holds the current values, uploading them if only the host has them;
    // of a packed variable, a buffer of its values unpacked (its kernel prepared by unpacking()),
    // added to `made`, whose owner frees it once the work that reads it is recorded; or, where the
    // kernels unpack it themselves (`packed`), its own buffer.
    deviceData(name, made = this.#unpacked, packed = false) {
        const entry = this.#entry(name);
        if (!entry.onDevice) {
            this.#write(entry, entry.host);
            entry.onDevice = true;
        }
        if (!this.#bits(entry) || packed) {
            return this.#bufferOf(entry);
        }
        const { masterDType, shape } = entry.variable;
        const values = this.#device.allocate(this.#device.byteLength(masterDType, sizeOf(shape)));
        made.push(values);
        this.#device.packed.unpack(entry.buffer, values, masterDType, sizeOf(shape), entry.bits);
        return values;
    }

    // Resolves once the kernels that unpack the packed variables of `names` have compiled.
    async unpacking(names) {
        const packed = names.filter((name) => this.#entries.has(name) && this.#bits(this.#entries.get(name)));
        if (packed.length > 0) {
            await this.#device.packed.prepare(packed.map((name) => {
                const { variable } = this.#entries.get(name);
                return { "dtype": variable.masterDType, "count": sizeOf(variable.shape), "bits": this.#bits(this.#entries.get(name)) };
            }));
        }
    }

    // Frees the buffers of unpacked values that deviceData() gave without a list of the caller's.
    releaseUnpacked() {
        this.#unpacked.splice(0).forEach((buffer) => this.#device.free(buffer));
    }

    // Replaces a variable's values with host values in its host representation.
    setHost(name, data) {
        const entry = this.#slot(name);
        requireFit(entry.variable, data);
        entry.host = data;
        entry.onDevice = false;
        entry.stamp = restamp(entry.stamp);
    }

    // Replaces a variable's values with those of a device buffer, copied on the device's queue,
    // or with what the variable's own buffer holds now, where a step wrote it in place.
    setDevice(name, buffer) {
        const entry = this.#slot(name);
        // A packed variable that a step assigns is packed no more.
        if (this.#bits(entry)) {
            if (entry.buffer) {
                this.#device.free(entry.buffer);
            }
            [entry.buffer, entry.bits] = [null, false];
        }
        const own = this.#bufferOf(entry);
        // A value computed in place is in the variable's buffer already (executable/in-place.js).
        if (buffer !== own) {
            this.#device.copy(buffer, own, this.#device.byteLength(entry.variable.masterDType, sizeOf(entry.variable.shape)));
        }
        entry.host = null;
        entry.onDevice = true;
        entry.stamp = restamp(entry.stamp);
    }

    // The stamp of a variable's value (stamps.js).
    stampOf(name) {
        return this.#slot(name).stamp;
    }

    // A variable's value changed where the store does not see it: as setDevice() of its own buffer.
    written(name) {
        const entry = this.#slot(name);
        entry.stamp = restamp(entry.stamp);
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
    // host holds one tensor of them at a time. Values of a dtype the device cannot hold (float64
    // state of an optimizer, int32 on "webgl") stay on the host, as placement keeps them.
    place(name, data) {
        const entry = this.#slot(name);
        if (this.#device.canStore?.(entry.variable.masterDType) === false) {
            this.setHost(name, data);
            return;
        }
        requireFit(entry.variable, data);
        this.#write(entry, data);
        entry.host = null;
        entry.onDevice = true;
        entry.stamp = restamp(entry.stamp);
    }

    // Frees a variable's memory and forgets its values: it starts again as a new one would.
    forget(name) {
        const entry = this.#entries.get(name);
        if (entry !== undefined) {
            if (entry.buffer) {
                this.#device.free(entry.buffer);
            }
            retire(entry.stamp);
            this.#entries.delete(name);
        }
    }

    // Frees the device's copies. The store cannot be used afterwards.
    dispose() {
        this.releaseUnpacked();
        for (const entry of this.#entries.values()) {
            if (entry.buffer) {
                this.#device.free(entry.buffer);
                entry.buffer = null;
            }
            retire(entry.stamp);
        }
        this.#entries.clear();
    }
}
