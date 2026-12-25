// The "remote" backend: a resource of another GradWeaver instance, which offers it over a channel
// (gw.backend.offerResources(), model/remote/peer.js). addResource({ backend: "remote", options:
// { channel, resource } }) shakes hands with it (connection.js) and makes a device that stands for
// the other instance's resource: its features and dtypes, whether the channel is still open, and
// the link to it once measured. With a `timeout`, a request that has no answer in time loses the
// resource.
// A model uses such a resource as a replica whose steps and variables are on the other instance
// (model/remote/remote-replica.js); nothing runs here, and "auto" never picks it.

import { Channel } from "./channel.js";
import { Connection } from "./connection.js";

// Settles as `answer` does, or rejects with `failed()` once `seconds` have passed without an
// answer: not before the messages that arrived meanwhile were taken in (a thread that was busy
// computing finds the answer and the timer due at once), and an answer that comes too late is
// freed. `lost()` is called when it is too late.
function within(answer, seconds, failed, lost = () => {}) {
    if (seconds === undefined) {
        return answer;
    }
    let settled = false;
    let late = false;
    return new Promise((resolve, reject) => {
        const timer = setTimeout(() => setTimeout(() => {
            if (!settled) {
                late = true;
                lost();
                reject(failed());
            }
        }, 0), seconds * 1000);
        answer.then((value) => {
            settled = true;
            clearTimeout(timer);
            if (late) {
                value?.tensors?.forEach((tensor) => tensor.dispose());
            } else {
                resolve(value);
            }
        }, (error) => {
            settled = true;
            clearTimeout(timer);
            reject(error);
        });
    });
}

// What a device of another instance's resource is to the rest of the library.
class RemoteDevice {
    // Its memory is the other instance's: values are read with an answer to wait for.
    hostMemory = false;
    features;
    dtypes;
    threads;
    // The limit of its memory, which the other instance set, or undefined.
    memoryLimit;
    // The seconds a request may take, or undefined.
    timeout;
    // The connection, the other instance's answer to the handshake, and the resource's info there.
    connection;
    welcome;
    peer;
    #destroyed = false;
    // Why it was lost, where a request took too long.
    #lost = null;

    constructor(connection, welcome, peer, timeout) {
        this.connection = connection;
        this.welcome = welcome;
        this.peer = peer;
        this.features = new Set(peer.features ?? []);
        this.dtypes = peer.dtypes;
        this.threads = peer.threads;
        this.memoryLimit = Number.isFinite(peer.memory) ? peer.memory : undefined;
        this.timeout = timeout;
    }

    // False once the resource was removed here or lost, or the connection ended.
    get alive() {
        return !this.#destroyed && this.#lost === null && this.connection.alive;
    }

    // Why it cannot be used: removed, a request that took too long, or the connection's reason.
    get reason() {
        return this.#destroyed ? "it was removed" : this.#lost ?? this.connection.reason;
    }

    // The link to the other instance once measured: { bytesPerSecond, latency }, or null.
    get link() {
        return this.connection.link;
    }

    /**
     * A request's answer (Connection.request()), within the timeout: past it, the resource is
     * lost, and the request rejects (a replica makes that a ResourceLostError).
     */
    answer(request) {
        const reason = `it gave no answer within ${this.timeout} s`;
        return within(request, this.timeout, () => new Error(`The other instance gave no answer within ${this.timeout} s.`), () => {
            this.#lost ??= reason;
        });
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
     * - options: { channel, resource, timeout }: a gw.backend.Channel to the other instance, the
     *   id of the resource it offers there, and the seconds a request may take (default: no limit)
     */
    async createDevice({ options }) {
        const { channel, resource, timeout } = options ?? {};
        // A timer takes at most 2^31 - 1 ms; a longer one would fire after 1 ms.
        if (timeout !== undefined && !(typeof timeout === "number" && timeout > 0 && timeout <= 2147483)) {
            throw new TypeError("The \"timeout\" of a \"remote\" resource is a number of seconds above 0, and at most 2,147,483.");
        }
        if (!(channel instanceof Channel)) {
            throw new TypeError("A \"remote\" resource needs { options: { channel, resource } }: a gw.backend.Channel to the other instance.");
        }
        if (typeof resource !== "string" || resource === "") {
            throw new TypeError("A \"remote\" resource needs { options: { channel, resource } }: the id of the resource the other instance offers.");
        }
        const connection = Connection.of(channel);
        const welcome = await within(connection.handshake(), timeout, () => new Error(`The other instance gave no answer within ${timeout} s.`));
        const peer = welcome.resources.find((info) => info.id === resource);
        if (!peer) {
            const offered = welcome.resources.map((info) => `"${info.id}"`).join(", ") || "none";
            throw new Error(`The other instance offers no resource "${resource}" on this channel. It offers: ${offered}.`);
        }
        return new RemoteDevice(connection, welcome, peer, timeout);
    }
};
