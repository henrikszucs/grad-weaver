// Public gw.backend.offerResources(): lets the instance at the other end of a channel use local
// resources (see "Remote peers" in docs/plans/2026-11-27-core-architecture.md). The other instance
// trains (connection.js, remote-replica.js); this one answers its messages (messages.js), one after
// the other, in order: the handshake (versions, ops, the offered resources), and for each replica
// it opens on an offered resource (peer-replica.js) its steps, variables and stores. A request
// that fails is answered with the error; one that needs no answer (setting variables, say) and
// fails is reported all the same, and the other side fails its next request with it. Every answer
// says how long its request waited here behind the others and how long it was handled, its
// results read ("waited", "seconds"), so that the other side can tell its link from the round
// trip. Nothing the other side sends runs as code: graphs are data, and ops are looked up by
// name. Whoever may connect is the application's decision, and with `memory` how much of a
// resource it may use (an account, core/memory-limit.js, charged while its requests are answered).

import { getResource, listResources } from "../../backend/registry.js";
import { Account, charged } from "../../core/memory-limit.js";
import { requireOptions } from "../../core/options.js";
import { bytesOf } from "../../data/memory-size.js";
import { Channel, END, FAIL, LISTEN, TRANSMIT } from "../../backend/remote/channel.js";
import { decodeMessage, encodeMessage, PROTOCOL } from "../../backend/remote/messages.js";
import { listOpVersions } from "../../ops/registry.js";
import { VERSION } from "../../version.js";
import { PeerReplica } from "./peer-replica.js";
import { KeptRows } from "./rows.js";

/**
 * Offers local resources (their ids, `options.resources`) to the instance at the other end of
 * `channel`, until the channel closes; the replicas it opened then go.
 */
export function offerResources(channel, options) {
    if (!(channel instanceof Channel)) {
        throw new TypeError("offerResources() needs a gw.backend.Channel.");
    }
    const resources = options?.resources;
    if (!Array.isArray(resources) || resources.length === 0) {
        throw new TypeError("offerResources() needs { resources }: the ids of the local resources to offer.");
    }
    for (const id of resources) {
        if (getResource(id).backend === "remote") {
            throw new TypeError(`Resource "${id}" is another instance's: only local resources can be offered.`);
        }
    }
    new Peer(channel, resources, accountsOf(options.memory, resources), cacheOf(options.cacheMemory));
}

// The bytes the other instance's samples may take here (`cacheMemory`: a size, or { host }), per
// replica: no limit without one.
function cacheOf(cacheMemory) {
    if (cacheMemory === undefined) {
        return Infinity;
    }
    const isObject = cacheMemory !== null && typeof cacheMemory === "object" && !Array.isArray(cacheMemory);
    return bytesOf(isObject ? requireOptions(cacheMemory, ["host"], "The \"cacheMemory\" of offerResources()").host ?? 0 : cacheMemory, "The \"cacheMemory\" of offerResources()");
}

// The accounts of the offered resources, of `memory` (a size for every one, or sizes by resource
// id; else no limit): resource id -> Account, which also tells the other side what it uses. A
// "js" resource then keeps a model's variables in its buffers, so that they are counted.
function accountsOf(memory = Infinity, resources) {
    const bySize = typeof memory === "number" || typeof memory === "string";
    if (!bySize && (memory === null || typeof memory !== "object" || Array.isArray(memory))) {
        throw new TypeError("The \"memory\" of offerResources() is a size for each resource, or sizes by resource id.");
    }
    const sizes = new Map(bySize ? resources.map((id) => [id, memory]) : Object.entries(memory));
    for (const id of sizes.keys()) {
        if (!resources.includes(id)) {
            throw new RangeError(`The "memory" of offerResources() names resource "${id}", which it does not offer.`);
        }
    }
    return new Map(resources.map((id) => {
        const { device } = getResource(id);
        if ("holdsVariables" in device) {
            device.holdsVariables = true;
        }
        const size = sizes.get(id) ?? Infinity;
        return [id, new Account(id, size === Infinity ? Infinity : bytesOf(size, `The "memory" of offerResources() for "${id}"`))];
    }));
}

// An error as a message carries it, so that the other side can make it again.
function errorData(error) {
    return { "name": error?.name ?? "Error", "message": String(error?.message ?? error), ...(Array.isArray(error?.diagnostics) ? { "diagnostics": error.diagnostics } : {}) };
}

class Peer {
    #channel;
    #offered;
    // Resource id -> the Account of what the other side may use of it.
    #accounts;
    // The bytes of samples a replica may keep here (rows.js).
    #cacheMemory;
    // Replica handle (the trainer's number) -> PeerReplica, and its resource's id.
    #replicas = new Map();
    #resources = new Map();
    // The messages, answered one after the other.
    #queue = Promise.resolve();

    constructor(channel, offered, accounts, cacheMemory) {
        this.#channel = channel;
        this.#offered = new Set(offered);
        this.#accounts = accounts;
        this.#cacheMemory = cacheMemory;
        channel[LISTEN]({
            "message": (bytes) => {
                const arrived = performance.now();
                // A message whose handling rejects (the application's onError throwing on bytes
                // that are no message, say) ends the channel, not the queue: else no message
                // after it would be answered, and the replicas never freed.
                this.#queue = this.#queue.then(() => this.#handle(bytes, arrived)).catch((error) => this.#end(error));
            },
            "closed": () => {
                this.#queue = this.#queue.then(() => this.#closeAll());
            }
        });
    }

    async #handle(bytes, arrived) {
        if (this.#channel.closed) {
            return;
        }
        const start = performance.now();
        // The seconds it waited, and those until now; called as the answer's results are read.
        const times = () => ({ "waited": (start - arrived) / 1000, "seconds": (performance.now() - start) / 1000 });
        let message;
        try {
            message = decodeMessage(bytes);
        } catch (error) {
            this.#channel[FAIL](error);
            return;
        }
        const { header, tensors } = message;
        try {
            const account = this.#accounts.get(header.type === "open" ? header.resource : this.#resources.get(header.handle));
            const reply = account === undefined ? await this.#answer(header, tensors) : await charged(account, () => this.#answer(header, tensors));
            if (header.id !== undefined) {
                // With what the other side uses of the replica's resource now.
                await this.#send(() => ({ ...reply.header, "re": header.id, ...times(), ...(account === undefined ? {} : { "used": account.used }) }), reply.tensors);
            }
        } catch (error) {
            await this.#send(() => ({ "type": "error", "re": header.id ?? null, "error": errorData(error), ...times() }));
        } finally {
            tensors.forEach((tensor) => tensor.dispose());
        }
    }

    // Ends the channel after a message that could not be handled; its replicas go as it closes.
    #end(error) {
        try {
            this.#channel[END](`a message could not be handled: ${error?.message ?? error}`);
        } catch {
            // The application's own callbacks threw again: the channel has ended all the same.
        }
    }

    // `header` as encodeMessage() takes it: an object, or a function that gives it.
    async #send(header, tensors = []) {
        try {
            await this.#channel[TRANSMIT](await encodeMessage(header, tensors));
        } finally {
            tensors.forEach((tensor) => tensor.dispose());
        }
    }

    // What a message asks for: { header, tensors } to answer with.
    async #answer(header, tensors) {
        const none = { "header": { "type": "done" }, "tensors": [] };
        switch (header.type) {
            case "ping":
                return { "header": { "type": "pong" }, "tensors": [] };
            case "hello":
                return { "header": {
                    "type": "welcome",
                    "protocol": PROTOCOL,
                    "library": VERSION,
                    "ops": listOpVersions(),
                    // What the other side may use: the smaller of the resource's limit and the offer's.
                    "resources": listResources().filter((info) => this.#offered.has(info.id)).map((info) => {
                        const offered = this.#accounts.get(info.id).bytes;
                        const cache = this.#cacheMemory === Infinity ? {} : { "cacheMemory": this.#cacheMemory };
                        return offered === Infinity ? { ...info, ...cache } : { ...info, "memory": Math.min(info.memory ?? Infinity, offered), ...cache };
                    })
                }, "tensors": [] };
            case "open": {
                if (!this.#offered.has(header.resource)) {
                    throw new Error(`Resource "${String(header.resource)}" is not offered on this channel.`);
                }
                if (this.#replicas.has(header.handle)) {
                    throw new RangeError(`Replica ${String(header.handle)} is open already.`);
                }
                const replica = new PeerReplica(header.resource, header, tensors);
                replica.rows = new KeptRows(this.#cacheMemory);
                this.#replicas.set(header.handle, replica);
                this.#resources.set(header.handle, header.resource);
                return { "header": { "type": "opened", "notes": replica.notes, "plans": replica.plans(header.batch) }, "tensors": [] };
            }
            case "run": {
                const replica = this.#replica(header);
                const feeds = Object.fromEntries(header.feeds.map((name, index) => [name, tensors[index]]));
                // Samples named by number: put together from what is kept here and what came.
                const assembled = header.rows === undefined ? {} : replica.rows.assemble(header.rows, feeds);
                try {
                    const { results, plan } = await replica.run(header.step, header.store, { ...feeds, ...assembled }, header);
                    return { "header": { "type": "result", plan }, "tensors": results };
                } finally {
                    Object.values(assembled).forEach((tensor) => tensor.dispose());
                }
            }
            case "set":
                this.#replica(header).set(header.store, header.names, tensors);
                return none;
            case "read":
                return { "header": { "type": "values" }, "tensors": await this.#replica(header).read(header.store, header.names) };
            case "forget":
                this.#replica(header).forget(header.values);
                return none;
            case "own":
                this.#replica(header).own(header.store, header.names);
                return none;
            case "drop":
                this.#replica(header).drop(header.store);
                return none;
            case "close":
                // A replica whose "open" failed is closed too, as its model lets it go: nothing to do.
                this.#replicas.get(header.handle)?.dispose();
                this.#replicas.delete(header.handle);
                this.#resources.delete(header.handle);
                return none;
            default:
                throw new TypeError(`Unknown message "${String(header.type)}".`);
        }
    }

    #replica({ handle }) {
        const replica = this.#replicas.get(handle);
        if (!replica) {
            throw new RangeError(`There is no replica ${String(handle)} on this channel.`);
        }
        return replica;
    }

    // The channel ended: every replica it opened goes.
    #closeAll() {
        this.#replicas.forEach((replica) => replica.dispose());
        this.#replicas.clear();
    }
}
