// The memory of a prepared plan: when a value's buffer can be used again (the same rule on both
// kinds of devices), and the pools of free buffers that the results of later units take. A
// plan's memory is allocated once, when it is prepared; runs allocate nothing.

import { outputsOf } from "./steps.js";

/**
 * When the memory of each value can be used again: `lastUse` maps a value to the position, in
 * `order`, of the last unit that uses it. A passthrough result shares the memory of its input,
 * so the two are freed together: they count as one value, the first of them (`rootOf`).
 * - order: the units in the order in which they run
 * - kept:  values kept to the end of the step (its results, and the values it assigns)
 * Returns { lastUse, rootOf, keep }; `keep(index, position)` keeps a value at least that long.
 */
export function lastUses(order, kept) {
    const root = new Map();
    const rootOf = (index) => root.get(index) ?? index;
    const lastUse = new Map();
    const keep = (index, position) => lastUse.set(rootOf(index), Math.max(lastUse.get(rootOf(index)) ?? -1, position));
    order.forEach((unit, position) => {
        if (unit.passthrough) {
            root.set(unit.output, rootOf(unit.inputs[0]));
        }
        unit.inputs.forEach((input) => keep(input, position));
        outputsOf(unit).forEach((output) => keep(output, position));
    });
    kept.forEach((index) => keep(index, Infinity));
    return { lastUse, rootOf, keep };
}

/**
 * The buffers for the results of a plan's units, on one side of it. A result takes a buffer
 * when its unit is planned, and gives it back after its last use, for the results of later
 * units. Buffers of one key are interchangeable; the last one given back is the first taken.
 * - records:         one per value, { data, owned, ... }: take() sets `data`, and `owned` to true
 * - lastUse:         value -> the position of its last use (see lastUses())
 * - keyOf(index):    the key of the buffers that fit a value
 * - allocate(index): a new buffer for a value, when no free one fits
 */
export class BufferPool {
    #records;
    #lastUse;
    #keyOf;
    #allocate;
    // key -> [buffer]
    #free = new Map();
    // The values that hold a buffer of the pool, in the order in which they took it.
    #holders = new Set();

    constructor(records, lastUse, { keyOf, allocate }) {
        this.#records = records;
        this.#lastUse = lastUse;
        this.#keyOf = keyOf;
        this.#allocate = allocate;
    }

    // Gives a value a buffer of the plan.
    take(index) {
        const record = this.#records[index];
        record.owned = true;
        record.data = this.#free.get(this.#keyOf(index))?.pop() ?? this.#allocate(index);
        this.#holders.add(index);
    }

    // Takes back the buffers of the values whose last use is the unit at `position`.
    release(position) {
        for (const index of this.#holders) {
            if (this.#lastUse.get(index) === position) {
                const key = this.#keyOf(index);
                const free = this.#free.get(key) ?? [];
                free.push(this.#records[index].data);
                this.#free.set(key, free);
                this.#holders.delete(index);
            }
        }
    }
}
