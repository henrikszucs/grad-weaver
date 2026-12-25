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
import { setRemoteBytes } from "../../core/memory.js";
import { Tensor, VALUES } from "../../core/tensor/index.js";
import { ResourceLostError } from "../../errors.js";
import { fallbackResource, stepsOf } from "../compile.js";
import { withRandomStep } from "../replica.js";
import { RemoteStore, RemoteValue } from "./remote-store.js";
import { HeldRows } from "./rows.js";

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

export class RemoteReplica {
    #built;
    #connection;
    #handle = ++handles;
    #names;
    #stores = 0;
    #values = 0;
    #notes = [];
    // Step name -> the plan the other instance sent last.
    #plans = {};
    #opened;
    resource;
    device;
    variables;
    // The samples the other instance holds for this replica (rows.js).
    rows;

    /** As a local replica (replica.js): the steps `names`, holding the variables `held`. */
    constructor(built, resource, compile, names, held = undefined) {
        this.#built = built;
        this.resource = resource;
        this.device = getResource(resource).device;
        this.#connection = this.device.connection;
        requireOps(built.graph, this.device.welcome.ops, resource);
        // The other instance compiles with resources of its own: a fallback names one of this
        // one's, and there the ops its backend has no kernel for run on its CPU.
        const fallback = fallbackResource(compile.fallback) !== null;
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
            const starting = new VariableStore(built.graph);
            heldNames.forEach((name) => initial.push(starting.tensor(name)));
            this.#opened = this.#noted(this.#connection.request({
                "type": "open", "handle": this.#handle, "resource": this.device.peer.id, "graph": serializeGraph(built.graph),
                "steps": refs, "compile": { kernels, fusion, rewrites, fallback }, "names": heldNames, "batch": built.batch ?? 1
            }, initial)).then(({ header, tensors }) => {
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
        this.rows = new HeldRows(this.device.peer.cacheMemory ?? Infinity, this.device.welcome.loaders ?? []);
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
    async run(name, options, randomStep) {
        return (await this.runKept(name, options, randomStep)).map(({ host }) => host);
    }

    /**
     * As run(), of a stage of a model in sections (runStage() in distribution/sections/stage.js,
     * which says what it is given and resolves to): results may stay on the other instance, and
     * what stayed there (a RemoteValue) may be fed. Without `stays` and `leaves`, every result
     * comes here.
     */
    async runKept(name, { feeds = {}, variables, batch, stays, leaves, samples }, randomStep) {
        this.requireResource();
        const given = Object.entries(feeds);
        const held = Object.fromEntries(given.filter(([, value]) => value instanceof RemoteValue).map(([input, { id }]) => [input, id]));
        let sent = Object.fromEntries(given.filter(([, value]) => !(value instanceof RemoteValue)));
        checkFeeds(this.#built.graph, sent, batch);
        // Samples named by number (batch-shares.js, namedSamples()): only the rows the other
        // instance neither holds nor loads travel.
        const planned = samples !== undefined && this.rows.names(samples) ? this.rows.plan(samples.numbers, Object.fromEntries(samples.inputs.map((input) => [input, sent[input]])), samples) : null;
        sent = { ...sent, ...planned?.feeds };
        const { "feeds": named, step } = withRandomStep(this.#built.graph, sent, randomStep);
        const inputs = Object.keys(named);
        const size = batch ?? planned?.rows.numbers.length ?? this.#built.inputNames.map((input) => named[input]?.shape[0]).find((each) => each !== undefined) ?? 1;
        const keep = stays?.map((stay) => (stay ? ++this.#values : null));
        const answer = this.#request({
            "type": "run", "handle": this.#handle, "step": name, "store": variables.id, "feeds": inputs, "batch": size, "known": batch !== undefined, held, keep, leaves,
            ...(planned ? { "rows": { ...planned.rows, "counts": samples.counts } } : {})
        }, inputs.map((input) => named[input]));
        step?.dispose();
        Object.values(planned?.feeds ?? {}).forEach((tensor) => tensor.dispose());
        const { header, tensors } = await answer.catch((error) => {
            planned?.forget();
            throw error;
        });
        if (isObject(header.plan)) {
            this.#plans[name] = header.plan;
        }
        if (keep === undefined) {
            return tensors.map((tensor) => ({ "host": tensor, "kept": null }));
        }
        const arrived = tensors.values();
        return keep.map((id, index) => ({ "host": leaves[index] ? arrived.next().value ?? null : null, "kept": id === null ? null : new RemoteValue(this, id) }));
    }

    // Frees a result that stayed on the other instance.
    forget(id) {
        this.#connection.send({ "type": "forget", "handle": this.#handle, "values": [id] });
    }

    // Resolves once what was asked of the other instance so far is on its way (Connection.sent()).
    sent() {
        return this.#connection.sent();
    }

    ownStore(names) {
        const id = ++this.#stores;
        this.#connection.send({ "type": "own", "handle": this.#handle, "store": id, names });
        return new RemoteStore(this, id);
    }

    dropStore(id) {
        this.#connection.send({ "type": "drop", "handle": this.#handle, "store": id });
    }

    setVariables(store, names, values) {
        const tensors = names.map((name, index) => {
            const { shape, masterDType } = this.#built.graph.getVariable(name);
            return new Tensor(values[index], [...shape], { "dtype": masterDType });
        });
        this.#connection.send({ "type": "set", "handle": this.#handle, store, names }, tensors);
        tensors.forEach((tensor) => tensor.dispose());
    }

    async readVariables(store, names) {
        const { tensors } = await this.#request({ "type": "read", "handle": this.#handle, store, names });
        const values = names.map((_, index) => tensors[index][VALUES].slice());
        tensors.forEach((tensor) => tensor.dispose());
        return values;
    }

    // Frees the replica on the other instance, if it can still be reached.
    dispose() {
        this.#connection.send({ "type": "close", "handle": this.#handle });
    }

    // A request whose failure, where the connection ended or it took too long, is that the
    // resource was lost.
    async #request(header, tensors) {
        try {
            return await this.#noted(this.#connection.request(header, tensors));
        } catch (error) {
            throw this.#lost() ?? error;
        }
    }

    // A request's answer within the resource's timeout, the bytes it says this instance holds there
    // noted for gw.memory().
    async #noted(request) {
        const answer = await this.device.answer(request);
        if (Number.isFinite(answer.header.used)) {
            setRemoteBytes(this.resource, answer.header.used);
        }
        return answer;
    }

    // The ResourceLostError of this resource, if it was removed or its connection ended.
    #lost() {
        return this.device.alive ? null : new ResourceLostError(this.resource, this.device.reason);
    }
}
