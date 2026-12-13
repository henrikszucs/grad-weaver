// What a model holds on another GradWeaver instance through its replica there (remote-replica.js):
// its variables (RemoteStore), and results of steps that stay there for a later step (RemoteValue).

// A store of variables on the other instance: the replica's own (0), or a pass's (withOwn()).
export class RemoteStore {
    #replica;
    id;

    constructor(replica, id) {
        this.#replica = replica;
        this.id = id;
    }

    // A store of a pass: the variables `names` of its own, starting from their starting values.
    withOwn(names) {
        return this.#replica.ownStore(names);
    }

    // Sets a variable's values (in its host representation); sent without waiting for an answer.
    set(name, data) {
        this.setAll([name], [data]);
    }

    // As set(): the values are sent, and the caller lets them go.
    place(name, data) {
        this.set(name, data);
    }

    // Sets several variables in one message, as set() does one.
    setAll(names, values) {
        this.#replica.setVariables(this.id, names, values);
    }

    // Resolves to a copy of a variable's values, read from the other instance.
    async hostData(name) {
        return (await this.readAll([name]))[0];
    }

    // Resolves to copies of several variables' values, read in one round trip.
    readAll(names) {
        return this.#replica.readVariables(this.id, names);
    }

    get(name) {
        throw new Error(`The values of variable "${name}" are on another instance; read them with hostData().`);
    }

    dispose() {
        if (this.id !== 0) {
            this.#replica.dropStore(this.id);
        }
    }
}

// A step's result that stayed on the other instance, under a number: fed to a later step there in
// place of a tensor, until it is disposed.
export class RemoteValue {
    #replica;
    id;
    #disposed = false;

    constructor(replica, id) {
        this.#replica = replica;
        this.id = id;
    }

    dispose() {
        if (!this.#disposed) {
            this.#disposed = true;
            this.#replica.forget(this.id);
        }
    }
}
