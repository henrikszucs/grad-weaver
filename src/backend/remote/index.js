// The "remote" backend: a resource of another GradWeaver instance, which offers it over a channel
// (gw.backend.offerResources(), model/remote/peer.js). addResource({ backend: "remote", options:
// { channel, resource } }) shakes hands with it (connection.js) and makes a device that stands for
// the other instance's resource: its features and dtypes, and whether the channel is still open.
// A model uses such a resource as a replica whose steps and variables are on the other instance
// (model/remote/remote-replica.js); nothing runs here, and "auto" never picks it.

import { Channel } from "./channel.js";
import { Connection } from "./connection.js";

// What a device of another instance's resource is to the rest of the library.
class RemoteDevice {
    // Its memory is the other instance's: values are read with an answer to wait for.
    hostMemory = false;
    features;
    dtypes;
    threads;
    // The limit of its memory, which the other instance set, or undefined.
    memoryLimit;
    // The connection, the other instance's answer to the handshake, and the resource's info there.
    connection;
    welcome;
    peer;
    #destroyed = false;

    constructor(connection, welcome, peer) {
        this.connection = connection;
        this.welcome = welcome;
        this.peer = peer;
        this.features = new Set(peer.features ?? []);
        this.dtypes = peer.dtypes;
        this.threads = peer.threads;
        this.memoryLimit = Number.isFinite(peer.memory) ? peer.memory : undefined;
    }

    // False once the resource was removed here, or the connection ended.
    get alive() {
        return !this.#destroyed && this.connection.alive;
    }

    // Why it cannot be used: removed, or the connection's reason.
    get reason() {
        return this.#destroyed ? "it was removed" : this.connection.reason;
    }

    destroy() {
        this.#destroyed = true;
    }
}

export default {
    "name": "remote",
    "interfaceVersion": 1,
    // Kernels of plugins are not for it: the other instance compiles the steps with its own.
    "runsKernels": false,
    // There is always a way to another instance; whether one answers is up to the channel.
    async isAvailable() {
        return true;
    },
    /**
     * - options: { channel, resource }: a gw.backend.Channel to the other instance, and the id of
     *   the resource it offers there
     */
    async createDevice({ options }) {
        const { channel, resource } = options ?? {};
        if (!(channel instanceof Channel)) {
            throw new TypeError("A \"remote\" resource needs { options: { channel, resource } }: a gw.backend.Channel to the other instance.");
        }
        if (typeof resource !== "string" || resource === "") {
            throw new TypeError("A \"remote\" resource needs { options: { channel, resource } }: the id of the resource the other instance offers.");
        }
        const connection = Connection.of(channel);
        const welcome = await connection.handshake();
        const peer = welcome.resources.find((info) => info.id === resource);
        if (!peer) {
            const offered = welcome.resources.map((info) => `"${info.id}"`).join(", ") || "none";
            throw new Error(`The other instance offers no resource "${resource}" on this channel. It offers: ${offered}.`);
        }
        return new RemoteDevice(connection, welcome, peer);
    }
};
