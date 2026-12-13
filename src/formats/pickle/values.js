// What the pickle reader makes of a pickle (reader.js), and what a pickle may do to them: Python's
// plain values as JavaScript's, and for anything that would run code a record of what was asked
// for, which nothing here ever runs. None is null, a bool a boolean, an int a number (a BigInt beyond 2^53), a float a number, a str a
// string, bytes and bytearray a Uint8Array, a list an Array, a dict a Map (keys by value where they
// are strings and numbers, by identity where they are objects), a set and a frozenset a Set; and:

import { damagedFile } from "../limits.js";

/** A global, by name (`GLOBAL`, `STACK_GLOBAL`): never looked up. */
export class PickleGlobal {
    constructor(module, name) {
        this.module = module;
        this.name = name;
    }

    toString() {
        return `${this.module}.${this.name}`;
    }
}

/**
 * A call of a global or of anything else (`REDUCE`, `NEWOBJ`, `NEWOBJ_EX`, `OBJ`, `INST`): never
 * made. `callee` is what would be called, `args` its arguments, `kwargs` a Map or null; what the
 * pickle then did to the result is kept with it: `state` (`BUILD`, or undefined), `items`
 * (`APPEND`, `APPENDS`, `ADDITEMS`) and `entries` (`SETITEM`, `SETITEMS`, [key, value] pairs).
 */
export class PickleCall {
    constructor(callee, args, kwargs = null) {
        this.callee = callee;
        this.args = args;
        this.kwargs = kwargs;
        // `state` is undefined until BUILD sets it (not set here: a bundle minifies an assignment of
        // undefined to "state=void 0", which tests/package/dist.test.js holds against).
        this.items = [];
        this.entries = [];
    }
}

/** A tuple: its `items`, an Array. */
export class PickleTuple {
    constructor(items) {
        this.items = items;
    }
}

/** A persistent id (`PERSID`, `BINPERSID`): what the pickler's persistent_id() gave, as `id`. */
export class PicklePersistent {
    constructor(id) {
        this.id = id;
    }
}

/** What a value is, for the messages: "None", "Map", "PickleTuple", "number". */
export const kindOf = (value) => (value === null ? "None" : (typeof value === "object" ? value.constructor?.name ?? "object" : typeof value));

/** Adds `items` to a list or a call's result (APPEND, APPENDS), or to a set (ADDITEMS, `what`). */
export function append(target, items, what) {
    // One at a time: an APPENDS of a million items would overflow a spread's arguments.
    const list = Array.isArray(target) ? target : (target instanceof PickleCall ? target.items : null);
    if (list !== null) {
        items.forEach((item) => list.push(item));
    } else if (target instanceof Set && what === "ADDITEMS") {
        items.forEach((item) => target.add(item));
    } else {
        throw damagedFile("pickle", `${what} adds to a ${kindOf(target)}`);
    }
}

/** Sets the items of a dict or a call's result (SETITEM, SETITEMS, DICT: `what`), `items` key, value, key, ... */
export function setItems(target, items, what) {
    if (items.length % 2 !== 0) {
        throw damagedFile("pickle", `${what} has a key without a value`);
    }
    for (let index = 0; index < items.length; index += 2) {
        if (target instanceof Map) {
            target.set(items[index], items[index + 1]);
        } else if (target instanceof PickleCall) {
            target.entries.push([items[index], items[index + 1]]);
        } else {
            throw damagedFile("pickle", `${what} sets items of a ${kindOf(target)}`);
        }
    }
}
