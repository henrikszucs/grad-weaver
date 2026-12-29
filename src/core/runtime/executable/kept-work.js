// The work of a step on its weights alone, kept between its runs
// (docs/plans/done/2026-12-29-work-on-weights-kept.md): the kept part of its program (compiler/hoist.js),
// compiled as a part of its own (part.js), whose values a store of the device's own holds, shared
// with the device's other steps that work out the same values (kept-values.js). A run works them
// out again only where a variable they come from has another value than the one they were worked
// out from, as its stamp says (variables/stamps.js); the rest of the step reads them as variables.

import { hoist } from "../../compiler/hoist.js";
import { limitOf } from "../../memory-limit.js";
import { requireVariables } from "../step.js";
import { LocalVariables } from "../variables/local.js";
import { outsideValues } from "./host-run.js";
import { keptValuesOf } from "./kept-values.js";
import { assignedBy } from "./tails.js";
import { requireDeviceVariables } from "./units.js";

// Graph -> a number of its own, which begins the keys of its values kept: two graphs' variables of
// one name are two variables.
const graphs = new WeakMap();
let graphCount = 0;
// KeptWork made so far, which names each one's values to a resource's memory limit.
let serials = 0;

/**
 * Splits a step's program, built and rewritten but not yet placed, into the work it keeps between
 * its runs and the rest: { kept, program }, a KeptWork, or null where nothing is kept, and the
 * program the step runs (the rest, or the program as it was).
 * - graph, device, resource: the step's
 * - compile(program): the kept part, a program, compiled as a Part (part.js)
 */
export function keepWork(program, { graph, device, resource }, compile) {
    if (!graphs.has(graph)) {
        graphs.set(graph, ++graphCount);
    }
    const record = keptValuesOf(device);
    const prefix = `graph ${graphs.get(graph)}\n`;
    const values = [];
    const split = hoist(program, (key, value, sources) => {
        const kept = record.valueOf(prefix + key, value, sources);
        values.push(kept);
        return kept.name;
    });
    if (split === null) {
        return { "kept": null, program };
    }
    let part;
    try {
        part = compile(split.kept);
    } catch (error) {
        values.forEach((value) => record.drop(value));
        throw error;
    }
    // The rest's placement starts each value kept where the kept part leaves it (compiler/placement.js).
    if (!part.sides.hostMemory) {
        for (const { index, keptIndex } of split.values) {
            split.rest.values[index].home = part.sides.locationOf(split.kept.instructions.find(({ output }) => output === keptIndex));
        }
    }
    const firstVariable = program.values.find((value) => value.kind === "variable")?.name ?? program.assigns[0]?.variable ?? null;
    return { "kept": new KeptWork(record, values, part, { device, resource, firstVariable }), "program": split.rest };
}

export class KeptWork {
    #record;
    #values;
    #device;
    #resource;
    #token;
    // A variable the step reads or assigns, where it reads or assigns one: it then needs a store.
    #firstVariable;
    // The variables of the values kept, and those they are worked out from.
    #names;
    #sources;
    // The store of the last run that found every value current, until one is outdated.
    #currentFor = null;
    // The stores runs were given -> the same with the values kept (storeFor()).
    #stores = new WeakMap();
    // The runs that read the values now.
    #running = 0;
    // The kept part, compiled.
    part;

    constructor(record, values, part, { device, resource, firstVariable }) {
        this.#record = record;
        this.#values = values;
        this.#device = device;
        this.#resource = resource;
        this.#token = `kept/${++serials}`;
        this.#firstVariable = firstVariable;
        this.part = part;
        values.forEach((value) => record.hold(value, this));
        this.#names = values.map((value) => value.name);
        this.#sources = [...new Set(values.flatMap((value) => value.sources))].sort();
    }

    // True while a run reads the values.
    get running() {
        return this.#running > 0;
    }

    // The bytes of the values that are kept now, on the device or the host.
    get bytes() {
        return this.#values.reduce((total, value) => total + (value.held ? value.bytes : 0), 0);
    }

    // A value the step reads is outdated: the next run compares the stamps again.
    outdated() {
        this.#currentFor = null;
    }

    /**
     * The store a run reads its variables from: those of `variables`, and the values kept. Where it
     * was given none, the store of the values kept alone, if the step reads no other variable.
     * Checks the store given as the step would without values kept (a device's own for a device with
     * memory of its own).
     */
    storeFor(variables) {
        if (this.#firstVariable !== null) {
            (this.#device.hostMemory === false ? requireDeviceVariables : requireVariables)(variables, this.#firstVariable);
        }
        if (!variables) {
            return this.#record.store;
        }
        let store = this.#stores.get(variables);
        if (store === undefined) {
            store = new LocalVariables(variables, this.#record.store, this.#names);
            this.#stores.set(variables, store);
        }
        return store;
    }

    /**
     * On a device whose memory is host memory: works the values out again where they are not
     * current in `store` (storeFor()), then calls run(), the rest of the step, which reads them.
     * Returns what run() returns, or a Promise of it where the kept part's run is one (a device
     * whose threads are waited for asynchronously).
     */
    runOnHost(store, run) {
        this.#start();
        let result;
        try {
            const stamps = this.#stale(store);
            const pending = stamps === undefined ? undefined : this.#workOnHost(store, stamps);
            result = pending instanceof Promise ? pending.then(run) : run();
        } catch (error) {
            this.#end();
            throw error;
        }
        if (result instanceof Promise) {
            return result.finally(() => this.#end());
        }
        this.#end();
        return result;
    }

    // As runOnHost(), on a device with memory of its own, within the step's turn: a Promise.
    async runOnDevice(store, run) {
        this.#start();
        try {
            // A step before this one may have yet to give a variable they come from its value (tails.js).
            await assignedBy(this.#device, this.#sources);
            const stamps = this.#stale(store);
            if (stamps !== undefined) {
                await this.part.runOnDevice(new Map(), store, {});
                this.#worked(store, stamps);
            }
            return await run();
        } finally {
            this.#end();
        }
    }

    // Gives the values up and frees what they hold that no other step reads.
    dispose() {
        limitOf(this.#resource)?.forget(this.#token);
        this.part.clear();
        this.#values.forEach((value) => this.#record.release(value, this));
        this.#values = [];
    }

    #start() {
        this.#running++;
        // The values are memory that a resource's limit can take back, as it takes plans (memory-limit.js).
        limitOf(this.#resource)?.use(this.#token, () => this.#values.forEach((value) => this.#record.outdate(value)));
    }

    // A run that read the values ended: those outdated meanwhile are freed.
    #end() {
        this.#running--;
        this.#record.freeUnread(this.#values);
    }

    // Undefined where every value is current in `store`; else the stamps of the variables they come
    // from in it now (name -> stamp), or null where it gives none.
    #stale(store) {
        if (this.#currentFor === store) {
            return undefined;
        }
        const now = this.#stampsIn(store);
        if (now !== null && this.#values.every((value) => value.stamps !== null && value.sources.every((name, at) => value.stamps[at] === now.get(name)))) {
            this.#currentFor = store;
            return undefined;
        }
        return now;
    }

    #stampsIn(store) {
        const stamps = new Map();
        for (const name of this.#sources) {
            const stamp = store.stampOf?.(name);
            if (stamp === undefined) {
                return null;
            }
            stamps.set(name, stamp);
        }
        return stamps;
    }

    // Runs the kept part on a device whose memory is host memory: undefined, or a Promise.
    #workOnHost(store, stamps) {
        const pending = this.part.runOnHost(outsideValues(this.part.program, {}, store), store);
        if (pending instanceof Promise) {
            return pending.then(() => this.#worked(store, stamps));
        }
        this.#worked(store, stamps);
        return undefined;
    }

    // The kept part ran with the variables of the stamps `before` in `store`. A value is current
    // only where none of them was written meanwhile: its stamp was retired before the value was
    // known by it.
    #worked(store, before) {
        const after = before === null ? null : this.#stampsIn(store);
        let current = after !== null;
        for (const value of this.#values) {
            const same = after !== null && value.sources.every((name) => before.get(name) === after.get(name));
            this.#record.worked(value, same ? value.sources.map((name) => before.get(name)) : null);
            current &&= same;
        }
        this.#currentFor = current ? store : null;
    }
}
