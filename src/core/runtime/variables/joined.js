// A view of several variable stores as one, each under a prefix of its own: asked for
// "<prefix><name>", it gives variable <name> of the store of that prefix. A Computation's step
// that runs models (ops/eager/model-ops.js) reads their weights through one, where each model keeps
// them, under the names its graph declared for them, and writes what it assigns them (ops.update()).

// Has the methods of the stores it views (see LocalVariables, local.js), except withOwn() and tensor().
export class JoinedVariables {
    // [prefix, store], the longest prefix first.
    #stores;

    /** `stores`: prefix -> store (a Map, or an array of pairs). */
    constructor(stores) {
        this.#stores = [...stores].sort(([a], [b]) => b.length - a.length);
    }

    // Whether set() copies what it is given (MemoryVariableStore): as the stores viewed.
    get copiesOnSet() {
        return this.#stores.length > 0 && this.#stores.every(([, store]) => store.copiesOnSet === true);
    }

    // [prefix, store] of a name of the view.
    #entryOf(name) {
        const found = this.#stores.find(([prefix]) => name.startsWith(prefix));
        if (found === undefined) {
            throw new Error(`Unknown variable "${name}": it is of none of the stores viewed.`);
        }
        return found;
    }

    #prefixOf(name) {
        return this.#entryOf(name)[0];
    }

    // [store, the name in it] of a name of the view.
    #find(name) {
        const [prefix, store] = this.#entryOf(name);
        return [store, name.slice(prefix.length)];
    }

    get(name) {
        const [store, inner] = this.#find(name);
        return store.get(inner);
    }

    set(name, data) {
        const [store, inner] = this.#find(name);
        store.set(inner, data);
    }

    place(name, data) {
        const [store, inner] = this.#find(name);
        store.place(inner, data);
    }

    hostData(name) {
        const [store, inner] = this.#find(name);
        return store.hostData(inner);
    }

    deviceData(name, made, packed) {
        const [store, inner] = this.#find(name);
        return store.deviceData(inner, made, packed);
    }

    setHost(name, data) {
        const [store, inner] = this.#find(name);
        store.setHost(inner, data);
    }

    setDevice(name, buffer) {
        const [store, inner] = this.#find(name);
        store.setDevice(inner, buffer);
    }

    // The stamp of the value it gives for a variable: its store's (stamps.js).
    stampOf(name) {
        const [store, inner] = this.#find(name);
        return store.stampOf?.(inner);
    }

    written(name) {
        const [store, inner] = this.#find(name);
        store.written?.(inner);
    }

    // See DeviceVariableStore.unpacking() and releaseUnpacked(): each store's names, to each.
    async unpacking(names) {
        for (const [prefix, store] of this.#stores) {
            const own = names.filter((name) => this.#prefixOf(name) === prefix).map((name) => name.slice(prefix.length));
            if (own.length > 0) {
                await store.unpacking?.(own);
            }
        }
    }

    releaseUnpacked() {
        this.#stores.forEach(([, store]) => store.releaseUnpacked?.());
    }

    // The stores it views stay.
    dispose() {}
}
