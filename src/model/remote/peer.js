// Public gw.backend.offerResources(): lets the instance at the other end of a channel use local
// resources (see "Remote peers" in docs/plans/2026-11-27-core-architecture.md). The other instance
// trains (connection.js, remote-replica.js); this one answers its messages (messages.js), one after
// the other, in order: the handshake (versions, ops, the offered resources), and for each replica
// it opens on an offered resource (peer-replica.js) its steps, variables and stores. A request
// that fails is answered with the error; one that needs no answer (setting variables, say) and
// fails is reported all the same, and the other side fails its next request with it. Nothing the
// other side sends runs as code: graphs are data, and ops are looked up by name. Whoever may
// connect is the application's decision.

import { getResource, listResources } from "../../backend/registry.js";
import { Channel, END, FAIL, LISTEN, TRANSMIT } from "../../backend/remote/channel.js";
import { decodeMessage, encodeMessage, PROTOCOL } from "../../backend/remote/messages.js";
import { listOpVersions } from "../../ops/registry.js";
import { VERSION } from "../../version.js";
import { PeerReplica } from "./peer-replica.js";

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
    new Peer(channel, resources);
}

// An error as a message carries it, so that the other side can make it again.
function errorData(error) {
    return { "name": error?.name ?? "Error", "message": String(error?.message ?? error), ...(Array.isArray(error?.diagnostics) ? { "diagnostics": error.diagnostics } : {}) };
}

class Peer {
    #channel;
    #offered;
    // Replica handle (the trainer's number) -> PeerReplica.
    #replicas = new Map();
    // The messages, answered one after the other.
    #queue = Promise.resolve();

    constructor(channel, offered) {
        this.#channel = channel;
        this.#offered = new Set(offered);
        channel[LISTEN]({
            "message": (bytes) => {
                // A message whose handling rejects (the application's onError throwing on bytes
                // that are no message, say) ends the channel, not the queue: else no message
                // after it would be answered, and the replicas never freed.
                this.#queue = this.#queue.then(() => this.#handle(bytes)).catch((error) => this.#end(error));
            },
            "closed": () => {
                this.#queue = this.#queue.then(() => this.#closeAll());
            }
        });
    }

    async #handle(bytes) {
        if (this.#channel.closed) {
            return;
        }
        let message;
        try {
            message = decodeMessage(bytes);
        } catch (error) {
            this.#channel[FAIL](error);
            return;
        }
        const { header, tensors } = message;
        try {
            const reply = await this.#answer(header, tensors);
            if (header.id !== undefined) {
                await this.#send({ ...reply.header, "re": header.id }, reply.tensors);
            }
        } catch (error) {
            await this.#send({ "type": "error", "re": header.id ?? null, "error": errorData(error) });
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
            case "hello":
                return { "header": {
                    "type": "welcome",
                    "protocol": PROTOCOL,
                    "library": VERSION,
                    "ops": listOpVersions(),
                    "resources": listResources().filter((info) => this.#offered.has(info.id))
                }, "tensors": [] };
            case "open": {
                if (!this.#offered.has(header.resource)) {
                    throw new Error(`Resource "${String(header.resource)}" is not offered on this channel.`);
                }
                if (this.#replicas.has(header.handle)) {
                    throw new RangeError(`Replica ${String(header.handle)} is open already.`);
                }
                const replica = new PeerReplica(header.resource, header, tensors);
                this.#replicas.set(header.handle, replica);
                return { "header": { "type": "opened", "notes": replica.notes, "plans": replica.plans(header.batch) }, "tensors": [] };
            }
            case "run": {
                const feeds = Object.fromEntries(header.feeds.map((name, index) => [name, tensors[index]]));
                const { results, plan } = await this.#replica(header).run(header.step, header.store, feeds, header);
                return { "header": { "type": "result", plan }, "tensors": results };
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
