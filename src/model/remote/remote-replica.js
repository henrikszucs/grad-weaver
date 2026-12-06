// A model's replica on another GradWeaver instance's resource (a "remote" resource, see
// backend/remote/): it has the methods of a local replica (replica.js), and every one is a message
// to the other instance (peer.js, which opens a peer-replica.js for it). When it is made, it sends
// the model's graph, in the form a saved model holds it, the steps it runs (as positions in the
// graph), the compile options and the starting values of the variables it holds; the other
// instance compiles the steps for its own resource, and answers with what its compiler noted and
// the steps' plans (ready()). Its variable stores are numbered, 0 its own; a step names the store
// it runs with. A model that uses an op the other instance does not have fails before anything is
// sent, with the list.

import { getResource } from "../../backend/registry.js";
import { serializeGraph } from "../../core/graph/serialize.js";
import { checkFeeds } from "../../core/runtime/step.js";
import { VariableStore } from "../../core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../core/tensor/index.js";
import { notImplemented, ResourceLostError } from "../../errors.js";
import { stepsOf } from "../compile.js";
import { withRandomStep } from "../replica.js";

// Replicas made so far: each one's handle on its channel.
let handles = 0;

// Throws if the other instance lacks an op (of the version) that the graph uses: with the list.
function requireOps(graph, offered, resource) {
    const versions = new Map(offered.map(([name, list]) => [name, new Set(list)]));
    const missing = new Set(graph.nodes.filter((node) => !versions.get(node.op)?.has(node.version)).map((node) => `${node.op} (version ${node.version})`));
    if (missing.size > 0) {
        throw new Error(`The other instance of resource "${resource}" lacks ops this model uses: ${[...missing].join(", ")}. An op of your own or of a plugin must be defined there too (gw.ops.define()) before it offers its resources.`);
    }
}

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

// A store of variables on the other instance: its own (0), or a pass's (withOwn()).
class RemoteStore {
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
        this.#replica.setVariable(this.id, name, data);
    }

    // Resolves to a copy of a variable's values, read from the other instance.
    hostData(name) {
        return this.#replica.readVariable(this.id, name);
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

export class RemoteReplica {
    #built;
    #connection;
    #handle = ++handles;
    #names;
    #stores = 0;
    #notes = [];
    // Step name -> the plan the other instance sent last.
    #plans = {};
    #opened;
    resource;
    device;
    variables;

    /** As a local replica (replica.js): the steps `names`, holding the variables `held`. */
    constructor(built, resource, compile, names, held = undefined) {
        this.#built = built;
        this.resource = resource;
        this.device = getResource(resource).device;
        this.#connection = this.device.connection;
        requireOps(built.graph, this.device.welcome.ops, resource);
        // The other instance compiles with resources of its own: a fallback names one of this one's.
        if (compile.fallback !== undefined && compile.fallback !== "error") {
            throw notImplemented(`compile.fallback on another instance's resource ("${resource}")`);
        }
        const steps = stepsOf(built, names);
        this.#names = Object.keys(steps);
        const heldNames = held ?? [...built.graph.variables.keys()];
        const refs = Object.fromEntries(Object.entries(steps).map(([name, step]) => [name, {
            "fetches": step.fetches.map((value) => [value.node.id, value.index]),
            "assigns": (step.assigns ?? []).map((node) => node.id)
        }]));
        const { kernels, fusion, rewrites } = compile;
        // The starting values, made here from the initializers, which a graph does not hold; freed
        // once the request has copied them, and if anything here throws.
        const initial = [];
        try {
            const starting = new VariableStore(built.graph, heldNames);
            heldNames.forEach((name) => initial.push(starting.tensor(name)));
            this.#opened = this.#connection.request({
                "type": "open", "handle": this.#handle, "resource": this.device.peer.id, "graph": serializeGraph(built.graph),
                "steps": refs, "compile": { kernels, fusion, rewrites }, "names": heldNames
            }, initial).then(({ header, tensors }) => {
                tensors.forEach((tensor) => tensor.dispose());
                // The other instance's word: checked, so that diagnostics() and plan() can rely on it.
                if (!Array.isArray(header.notes) || !header.notes.every(isObject) || !isObject(header.plans) || !Object.values(header.plans).every(isObject)) {
                    throw new TypeError(`The other instance of resource "${resource}" answered without its compiler's notes and plans.`);
                }
                this.#notes = header.notes;
                this.#plans = header.plans;
            });
        } finally {
            initial.forEach((tensor) => tensor.dispose());
        }
        // Handled in ready().
        this.#opened.catch(() => {});
        this.variables = new RemoteStore(this, 0);
    }

    // Resolves once the other instance has compiled the steps; rejects with its CompileError.
    async ready() {
        try {
            await this.#opened;
        } catch (error) {
            throw this.#lost() ?? error;
        }
    }

    // Values are read with an answer to wait for, as a GPU's are.
    get onDevice() {
        return true;
    }

    get notes() {
        return this.#notes;
    }

    has(name) {
        return this.#names.includes(name);
    }

    // The plan the other instance sent last for the step: for the batch size it last ran.
    plan(name) {
        return this.#plans[name];
    }

    requireResource() {
        const lost = this.#lost();
        if (lost) {
            throw lost;
        }
    }

    // As a local replica's run(): the step runs on the other instance; resolves to its results.
    // The feeds are checked here first: steps follow each other without waiting (fit()), so a
    // step whose data does not fit must fail before the next one is sent, not when the other
    // instance gets to it.
    async run(name, { feeds = {}, variables }, randomStep) {
        this.requireResource();
        checkFeeds(this.#built.graph, feeds);
        const { "feeds": named, step } = withRandomStep(this.#built.graph, feeds, randomStep);
        const inputs = Object.keys(named);
        const batch = this.#built.inputNames.map((input) => named[input]?.shape[0]).find((size) => size !== undefined) ?? 1;
        const answer = this.#request({ "type": "run", "handle": this.#handle, "step": name, "store": variables.id, "feeds": inputs, batch }, inputs.map((input) => named[input]));
        step?.dispose();
        const { header, tensors } = await answer;
        if (isObject(header.plan)) {
            this.#plans[name] = header.plan;
        }
        return tensors;
    }

    ownStore(names) {
        const id = ++this.#stores;
        this.#connection.send({ "type": "own", "handle": this.#handle, "store": id, names });
        return new RemoteStore(this, id);
    }

    dropStore(id) {
        this.#connection.send({ "type": "drop", "handle": this.#handle, "store": id });
    }

    setVariable(store, name, data) {
        const { shape, masterDType } = this.#built.graph.getVariable(name);
        const tensor = new Tensor(data, [...shape], { "dtype": masterDType });
        this.#connection.send({ "type": "set", "handle": this.#handle, store, "names": [name] }, [tensor]);
        tensor.dispose();
    }

    async readVariable(store, name) {
        const { tensors } = await this.#request({ "type": "read", "handle": this.#handle, store, "names": [name] });
        const values = tensors[0][VALUES].slice();
        tensors.forEach((tensor) => tensor.dispose());
        return values;
    }

    // Frees the replica on the other instance, if it can still be reached.
    dispose() {
        this.#connection.send({ "type": "close", "handle": this.#handle });
    }

    // A request whose failure, where the connection ended, is that the resource was lost.
    async #request(header, tensors) {
        try {
            return await this.#connection.request(header, tensors);
        } catch (error) {
            throw this.#lost() ?? error;
        }
    }

    // The ResourceLostError of this resource, if it was removed or its connection ended.
    #lost() {
        return this.device.alive ? null : new ResourceLostError(this.resource, this.device.reason);
    }
}
