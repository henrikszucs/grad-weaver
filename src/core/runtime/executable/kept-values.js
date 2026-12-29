// The values that steps keep between their runs (kept-work.js), on one device: each is a variable
// of a store of the device's own, named after what it is (compiler/hoist.js keyOf()), and shared
// by every step on the device that works out the same value: a prediction's and an evaluation's
// cast of one weight. A value records the stamps of the variables it was worked out from
// (variables/stamps.js). A write that replaces one of those stamps outdates it: its steps work it
// out again at their next run, and its memory is freed at once, or once no run reads it, where a
// run does now. A value that no step reads any more is freed.

import { getDType } from "../../dtype/index.js";
import { Graph } from "../../graph/graph.js";
import { sizeOf } from "../../graph/shape.js";
import { DeviceVariableStore, MemoryVariableStore, VariableStore } from "../variables/index.js";
import { onRetired } from "../variables/stamps.js";

// Device -> its record.
const records = new WeakMap();
// Stamp -> the values worked out from a variable's value of that stamp.
const byStamp = new Map();

onRetired((stamp) => {
    const values = byStamp.get(stamp);
    if (values !== undefined) {
        [...values].forEach((value) => value.record.outdate(value));
    }
});

/** The record of the values kept on `device`, made the first time it is asked for. */
export function keptValuesOf(device) {
    let record = records.get(device);
    if (record === undefined) {
        record = new KeptValues(device);
        records.set(device, record);
    }
    return record;
}

class KeptValues {
    // The variables that hold the values, and the store of the device's own that holds them, of the
    // kind a model's replica makes for the device (model/replica.js).
    #graph = new Graph();
    store;
    #bytesOf;
    // Key -> its value: { record, key, name, sources, bytes, stamps, held, holders, unfreed }.
    // `stamps`: those of its sources it was worked out from, null where it is not current; `held`:
    // true where its memory holds it; `holders`: the KeptWork of each step that reads it;
    // `unfreed`: outdated while a run read it, and freed once none does.
    #byKey = new Map();
    #count = 0;

    constructor(device) {
        if (device.hostMemory === false) {
            this.store = new DeviceVariableStore(this.#graph, device, [], { "blank": true });
            // A value of a dtype the device cannot hold (float64 on a GPU) is kept on the host.
            this.#bytesOf = (dtype, count) => (device.canStore(dtype) ? device.byteLength(dtype, count) : getDType(dtype).array.BYTES_PER_ELEMENT * count);
        } else {
            this.store = device.holdsVariables ? new MemoryVariableStore(this.#graph, device) : new VariableStore(this.#graph);
            this.#bytesOf = (dtype, count) => getDType(dtype).array.BYTES_PER_ELEMENT * count;
        }
    }

    /**
     * The value of `key` ({ shape, dtype }, worked out from the variables named `sources`), made
     * the first time: a variable of the store's, held plain. A step holds it (hold()), or it is
     * dropped (drop()).
     */
    valueOf(key, { shape, dtype }, sources) {
        let value = this.#byKey.get(key);
        if (value === undefined) {
            const name = `\u0000kept/${++this.#count}`;
            this.#graph.addVariable(name, shape, { dtype, "trainable": true });
            value = { "record": this, key, name, sources, "bytes": this.#bytesOf(dtype, sizeOf(shape)), "stamps": null, "held": false, "holders": new Set(), "unfreed": false };
            this.#byKey.set(key, value);
        }
        return value;
    }

    // A step reads `value` (`holder`: its KeptWork).
    hold(value, holder) {
        value.holders.add(holder);
    }

    // A step no longer reads `value`: freed where no other step does.
    release(value, holder) {
        value.holders.delete(holder);
        this.drop(value);
    }

    // Frees `value` and forgets it, if no step reads it.
    drop(value) {
        if (value.holders.size === 0 && this.#byKey.get(value.key) === value) {
            this.#unindex(value);
            value.stamps = null;
            this.#forget(value);
            this.#graph.variables.delete(value.name);
            this.#byKey.delete(value.key);
        }
    }

    // `value` was worked out from its sources' values of these stamps; null where it is not current
    // all the same (a store without stamps, a source written meanwhile): it is never taken for
    // current then.
    worked(value, stamps) {
        this.#unindex(value);
        value.stamps = stamps;
        value.held = true;
        value.unfreed = false;
        stamps?.forEach((stamp) => {
            byStamp.set(stamp, (byStamp.get(stamp) ?? new Set()).add(value));
        });
    }

    // A variable that `value` was worked out from was written, or the memory is wanted elsewhere.
    outdate(value) {
        this.#unindex(value);
        value.stamps = null;
        value.holders.forEach((holder) => holder.outdated());
        value.unfreed = value.held;
        this.freeUnread([value]);
    }

    // Frees those of `values` that are outdated and that no run reads now.
    freeUnread(values) {
        for (const value of values) {
            if (value.unfreed && value.stamps === null && ![...value.holders].some((holder) => holder.running)) {
                this.#forget(value);
            }
        }
    }

    #forget(value) {
        this.store.forget(value.name);
        value.held = false;
        value.unfreed = false;
    }

    // The stamps of `value` find it no more.
    #unindex(value) {
        value.stamps?.forEach((stamp) => {
            const values = byStamp.get(stamp);
            values?.delete(value);
            if (values?.size === 0) {
                byStamp.delete(stamp);
            }
        });
    }
}
