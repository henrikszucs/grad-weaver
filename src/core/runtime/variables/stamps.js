// The stamps of variables' values: each value a variable takes gets a number of its own, which is
// never given again in the process, so equal stamps mean equal values, whatever store holds
// them. A store gives a variable a stamp when it first holds it, and a new one at every write.
// The work kept between a step's runs records the stamps of what it was worked out from
// (compiler/hoist.js, executable/kept-work.js). The stamps that writes replace, and those of a
// store that is disposed, are told to listeners: the record of kept values, which frees what
// was worked out from them, and to tests.

let last = 0;
const listeners = new Set();

/** A stamp never given before. */
export function newStamp() {
    return ++last;
}

/** The stamp of a variable's new value, in place of `old`, which is told to the listeners. */
export function restamp(old) {
    retire(old);
    return ++last;
}

/** Tells the listeners that no value has the stamp `stamp` any more. */
export function retire(stamp) {
    if (stamp !== undefined) {
        listeners.forEach((listener) => listener(stamp));
    }
}

/** Has `callback` told of each stamp that no value has any more. Returns what stops it. */
export function onRetired(callback) {
    listeners.add(callback);
    return () => listeners.delete(callback);
}
