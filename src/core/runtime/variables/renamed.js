// A view of a variable store in which some variables go by other names: asked for a variable of
// `names` (name -> the name of another variable of the same shape and dtypes), it gives that
// other one's values. A model reads its weights' running averages through one, in the place of
// the weights themselves (model/averages.js). For reading: nothing assigns a renamed variable.

// Has the methods of the store it views (see LocalVariables, local.js), except withOwn() and tensor().
export class RenamedVariables {
    #store;
    #names;

    constructor(store, names) {
        this.#store = store;
        this.#names = names;
    }

    #nameOf(name) {
        return this.#names.get(name) ?? name;
    }

    get copiesOnSet() {
        return this.#store.copiesOnSet === true;
    }

    get(name) {
        return this.#store.get(this.#nameOf(name));
    }

    set(name, data) {
        this.#store.set(this.#nameOf(name), data);
    }

    place(name, data) {
        this.#store.place(this.#nameOf(name), data);
    }

    hostData(name) {
        return this.#store.hostData(this.#nameOf(name));
    }

    deviceData(name, made, packed) {
        return this.#store.deviceData(this.#nameOf(name), made, packed);
    }

    setHost(name, data) {
        this.#store.setHost(this.#nameOf(name), data);
    }

    setDevice(name, buffer) {
        this.#store.setDevice(this.#nameOf(name), buffer);
    }

    // The stamp of the value it gives for a variable: the other variable's (stamps.js).
    stampOf(name) {
        return this.#store.stampOf?.(this.#nameOf(name));
    }

    written(name) {
        this.#store.written?.(this.#nameOf(name));
    }

    async unpacking(names) {
        await this.#store.unpacking?.(names.map((name) => this.#nameOf(name)));
    }

    releaseUnpacked() {
        this.#store.releaseUnpacked?.();
    }

    // The store it views stays.
    dispose() {}
}
