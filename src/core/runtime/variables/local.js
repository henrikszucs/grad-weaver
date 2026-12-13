// The store that withOwn() makes: some variables of its own, every other one its parent store's.

// See VariableStore.withOwn(). Has the methods of the store it was made from, except withOwn().
export class LocalVariables {
    #shared;
    #own;
    #names;

    constructor(shared, own, names) {
        this.#shared = shared;
        this.#own = own;
        this.#names = new Set(names);
    }

    // Whether set() copies what it is given (MemoryVariableStore): as the store it was made from.
    get copiesOnSet() {
        return this.#shared.copiesOnSet === true;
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

    place(name, data) {
        this.#storeOf(name).place(name, data);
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
