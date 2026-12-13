// The variables of a model in sections, each in the store of the section that owns it, as one
// store: for saving a model, loading weights into it, and giving it its starting values.

export class SectionVariables {
    #replicas;
    #owners;

    /** `replicas` are the sections' replicas, `owners` variable name -> its section. */
    constructor(replicas, owners) {
        this.#replicas = replicas;
        this.#owners = owners;
    }

    #storeOf(name) {
        return this.#replicas[this.#owners.get(name)].variables;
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
}
