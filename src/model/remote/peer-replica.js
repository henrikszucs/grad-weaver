// On an instance that offers its resources (peer.js): one replica of a model that another instance
// trains, which it opened over a channel (remote-replica.js is the other side). It is made from
// the model's graph, sent in the form a saved model holds it, and compiled for the local resource,
// as the trainer's own replicas are; its variables start from the values the trainer sent, since a
// graph holds no initializers. Its stores are numbered by the trainer: 0 is the replica's own, the
// others are a pass's accumulators (withOwn()).

import { getResource } from "../../backend/registry.js";
import { Variable } from "../../core/graph/graph.js";
import { deserializeGraph } from "../../core/graph/serialize.js";
import { Tensor, VALUES } from "../../core/tensor/index.js";
import { compileExecutables, executableOptions } from "../compile.js";
import { runStage } from "../distribution/sections/stage.js";
import { storeFor } from "../replica.js";

// A step as remote-replica.js sends it: its fetches as [node, output] and its assigns as nodes,
// positions in the graph's nodes. Checked: the message may not be what it claims.
function stepOf(graph, { fetches, assigns }) {
    const node = (index) => {
        const found = Number.isInteger(index) ? graph.nodes[index] : undefined;
        if (!found) {
            throw new RangeError(`A step names node ${String(index)}, which the graph does not have.`);
        }
        return found;
    };
    return {
        "fetches": fetches.map(([index, output]) => node(index).outputs[output] ?? node(-1)),
        "assigns": assigns.map((index) => {
            const assign = node(index);
            if (assign.op !== "assign") {
                throw new TypeError(`A step assigns with node ${index}, which is a "${assign.op}".`);
            }
            return assign;
        })
    };
}

export class PeerReplica {
    #graph;
    #device;
    // Step name -> Executable.
    #steps;
    // Store number -> store.
    #stores = new Map();
    // Number -> a result that stays here for a later step (a tensor).
    #held = new Map();
    // Step name -> the batch size of the last plan the trainer was given.
    #planned = new Map();

    /**
     * Opens a replica on the local `resource` from an "open" message: { graph, steps, compile
     * ({ kernels, fusion, rewrites, fallback }: fallback true for a model with one), names } (the
     * variables it holds) and `initial`, their starting values (tensors, in order).
     * Throws a CompileError if a step cannot be compiled here.
     */
    constructor(resource, { graph: data, steps, compile = {}, names }, initial) {
        const { backend, device } = getResource(resource);
        this.#device = device;
        const graph = deserializeGraph(data);
        this.#graph = graph;
        if (!Array.isArray(names) || names.length !== initial.length) {
            throw new TypeError("The starting values of a replica do not match its variables.");
        }
        names.forEach((name, index) => {
            const { shape, dtype, masterDType, trainable } = graph.getVariable(name);
            graph.variables.set(name, new Variable(name, shape, { dtype, masterDType, trainable, "initialValue": initial[index][VALUES].slice() }));
        });
        const store = storeFor(graph, device, names);
        try {
            // A model with a fallback on the other instance: here, the ops the backend has no
            // kernel for run on the CPU, with the "js" kernels.
            if (compile.fallback !== undefined && typeof compile.fallback !== "boolean") {
                throw new TypeError("The compile option fallback of a replica must be true or false.");
            }
            const fallback = compile.fallback === true && device.hostMemory === false ? { "backend": "js" } : null;
            const options = executableOptions(compile, { resource, backend, device, fallback });
            this.#steps = compileExecutables(graph, Object.fromEntries(Object.entries(steps).map(([name, step]) => [name, stepOf(graph, step)])), options);
        } catch (error) {
            store.dispose();
            throw error;
        }
        this.#stores.set(0, store);
    }

    // What the compiler noted about every step.
    get notes() {
        return Object.values(this.#steps).flatMap((step) => step.notes);
    }

    // The plans of every step for a batch size: what the trainer shows before a step has run, and
    // what it decides by whether a section of a model fits here.
    plans(batch = 1) {
        if (!Number.isSafeInteger(batch) || batch < 1) {
            throw new RangeError("The batch size of a replica's plans must be a whole number above 0.");
        }
        return Object.fromEntries(Object.entries(this.#steps).map(([name, step]) => [name, step.plan(batch)]));
    }

    /**
     * Runs the step `name` on `feeds` (input name -> tensor) with the store `store`. Resolves to
     * { results, plan }: the step's results, and its plan where the batch size differs from the
     * last one the trainer was given (else null).
     * - batch, known: the batch size, and whether the trainer says it because the feeds may not
     *   (a stage of a model in sections)
     * - held:   input name -> the number of a result that stayed here
     * - keep:   per result, the number under which it stays here, or null; undefined for none
     * - leaves: per result, whether it is sent; undefined for all
     */
    async run(name, store, feeds, { batch, known = false, held = {}, keep, leaves }) {
        const step = this.#step(name);
        const all = { ...feeds };
        for (const [input, number] of Object.entries(held)) {
            if (!this.#held.has(number)) {
                throw new RangeError(`There is no result ${String(number)} on this replica.`);
            }
            all[input] = this.#held.get(number);
        }
        const here = { "onDevice": this.#device.hostMemory === false, "run": async (_, options) => step.run(options) };
        const options = { "feeds": all, "variables": this.#store(store), "batch": known ? batch : undefined };
        const made = await runStage(here, name, { ...options, "stays": keep?.map((number) => number !== null) ?? [], "leaves": leaves ?? [] });
        const results = [];
        made.forEach(({ host, kept }, index) => {
            const stays = typeof keep?.[index] === "number";
            const sent = leaves === undefined || leaves[index] === true;
            if (stays) {
                this.#held.get(keep[index])?.dispose();
                this.#held.set(keep[index], kept);
            }
            if (sent) {
                // What is sent is freed then: one that stays too is sent as a copy.
                results.push(stays && host === kept ? new Tensor(host[VALUES].slice(), [...host.shape], { "dtype": host.dtype }) : host);
            }
            if (!stays && kept !== host) {
                kept.dispose();
            } else if (!stays && !sent) {
                host.dispose();
            }
        });
        let plan = null;
        if (batch !== this.#planned.get(name)) {
            this.#planned.set(name, batch);
            plan = step.plan(batch);
        }
        return { results, plan };
    }

    // Frees results that stayed here, by their numbers.
    forget(numbers) {
        for (const number of numbers) {
            this.#held.get(number)?.dispose();
            this.#held.delete(number);
        }
    }

    // Sets the variables `names` of a store to the values of `tensors` (their master dtype).
    set(store, names, tensors) {
        const target = this.#store(store);
        names.forEach((name, index) => target.set(name, tensors[index][VALUES].slice()));
    }

    // The values of the variables `names` of a store, as tensors (their master dtype).
    async read(store, names) {
        const source = this.#store(store);
        const tensors = [];
        for (const name of names) {
            const values = await source.hostData(name);
            const { shape, masterDType } = this.#graph.getVariable(name);
            tensors.push(new Tensor(values.slice(), [...shape], { "dtype": masterDType }));
        }
        return tensors;
    }

    // A store of a pass: the variables `names` of its own, starting from their starting values.
    own(store, names) {
        if (store === 0 || this.#stores.has(store)) {
            throw new RangeError(`Store ${store} exists already.`);
        }
        this.#stores.set(store, this.#stores.get(0).withOwn(names));
    }

    drop(store) {
        if (store !== 0) {
            this.#stores.get(store)?.dispose();
            this.#stores.delete(store);
        }
    }

    // Frees the compiled steps and every store.
    dispose() {
        this.forget([...this.#held.keys()]);
        Object.values(this.#steps).forEach((step) => step.dispose());
        [...this.#stores.keys()].reverse().forEach((store) => this.#stores.get(store).dispose());
        this.#stores.clear();
    }

    #step(name) {
        if (!Object.hasOwn(this.#steps, name)) {
            throw new RangeError(`There is no step "${String(name)}" on this replica.`);
        }
        return this.#steps[name];
    }

    #store(store) {
        const found = this.#stores.get(store);
        if (!found) {
            throw new RangeError(`There is no store ${String(store)} on this replica.`);
        }
        return found;
    }
}
