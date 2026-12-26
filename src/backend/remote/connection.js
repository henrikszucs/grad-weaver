// The side of a channel that uses another instance's resources (peer.js is the other side): the
// handshake, requests, each answered by a message that names it, and messages that need no answer
// (setting variables), all sent in order. One connection per channel, which the remote resources
// on that channel share. A request fails when the other side reports an error (made again here,
// a CompileError with its diagnostics), and every request fails once the channel has closed, or
// once a message that needed no answer failed on the other side. Each answer says how long its
// request waited and was handled there; the rest of its round trip tells what the link is like
// (link.js).

import { CompileError } from "../../errors.js";
import { VERSION } from "../../version.js";
import { END, LISTEN, TRANSMIT } from "./channel.js";
import { LinkEstimate } from "./link.js";
import { decodeMessage, encodeMessage, PROTOCOL } from "./messages.js";

const connections = new WeakMap();
// Every so many requests, one more pings: small requests are rare in training.
const PING_EVERY = 64;

// True for a diagnostic as a CompileError lists them: the other side may send anything.
function isDiagnostic(item) {
    return item !== null && typeof item === "object" && !Array.isArray(item) && typeof item.message === "string" && ["error", "warning", "info"].includes(item.level);
}

// An error that the other side sent ({ name, message, diagnostics }), made again; of the
// diagnostics of a CompileError, those that are diagnostics. Never throws, whatever was sent.
function errorOf(data) {
    const diagnostics = data?.name === "CompileError" && Array.isArray(data.diagnostics) ? data.diagnostics.filter(isDiagnostic) : [];
    if (diagnostics.some((diagnostic) => diagnostic.level === "error")) {
        return new CompileError(diagnostics);
    }
    const error = new Error(`The other instance reports: ${String(data?.message ?? "an error")}`);
    error.name = typeof data?.name === "string" ? data.name : "Error";
    return error;
}

export class Connection {
    #channel;
    // Request number -> { resolve, reject, bytes (sent), left (when it started to leave, or null) }.
    #pending = new Map();
    #link = new LinkEstimate();
    // Requests made so far, for the pings among them (see ping()).
    #requests = 0;
    // Pings without their answer yet.
    #pings = 0;
    #next = 0;
    // Why the connection cannot be used any more, once it cannot: a string.
    #ended = null;
    #welcome = null;
    // The last message's way out (the channel's Promise): see sent().
    #sent = Promise.resolve();

    /** The connection over a channel: the one made before, or a new one. */
    static of(channel) {
        let connection = connections.get(channel);
        if (connection === undefined) {
            connection = new Connection(channel);
            connections.set(channel, connection);
        }
        return connection;
    }

    constructor(channel) {
        this.#channel = channel;
        channel[LISTEN]({
            "message": (bytes) => this.#receive(bytes),
            "closed": (reason) => this.#end(`the connection closed${reason ? `: ${reason}` : ""}`)
        });
    }

    // True until the channel closed or something failed on the other side.
    get alive() {
        return this.#ended === null;
    }

    // Why it cannot be used, or null.
    get reason() {
        return this.#ended;
    }

    // { bytesPerSecond, latency } of the connection once measured, else null (link.js).
    get link() {
        return this.#link.link;
    }

    /**
     * The other instance's answer to the handshake, asked for once: { protocol, library, ops
     * ([name, [versions]]), resources (ResourceInfo of each one it offers) }. Rejects where the
     * protocols differ.
     */
    handshake() {
        // An answer given before the connection ended says nothing of it now.
        if (this.#ended !== null) {
            return Promise.reject(this.#unusable());
        }
        this.#welcome ??= this.request({ "type": "hello", "protocol": PROTOCOL, "library": VERSION }).then(({ header, tensors }) => {
            tensors.forEach((tensor) => tensor.dispose());
            if (header.protocol !== PROTOCOL) {
                throw new Error(`The other instance (GradWeaver ${String(header.library)}) speaks protocol ${String(header.protocol)}, this one (${VERSION}) protocol ${PROTOCOL}: update one of them.`);
            }
            this.#ping();
            this.#ping();
            return header;
        });
        return this.#welcome;
    }

    /**
     * Sends a request: `header` and `tensors` (copied as it is called, so the caller may free them
     * at once). Resolves to the answer, { header, tensors } (the tensors the caller's to free).
     */
    request(header, tensors = []) {
        if (this.#ended !== null) {
            return Promise.reject(this.#unusable());
        }
        if (++this.#requests % PING_EVERY === 0) {
            this.#ping();
        }
        const id = ++this.#next;
        const entry = { "bytes": 0, "left": null };
        const answer = new Promise((resolve, reject) => this.#pending.set(id, Object.assign(entry, { resolve, reject })));
        this.#transmit({ ...header, id }, tensors, entry);
        return answer;
    }

    // A small request that the other instance answers at once: a latency for the link (link.js).
    #ping() {
        this.#pings++;
        this.request({ "type": "ping" }).then(({ tensors }) => tensors.forEach((tensor) => tensor.dispose()), () => {}).finally(() => {
            this.#pings--;
        });
    }

    // Sends a message that needs no answer (as request()).
    send(header, tensors = []) {
        if (this.#ended === null) {
            this.#transmit(header, tensors);
        }
    }

    // Resolves once every message so far was handed to the application's connection, as far as its
    // send() tells. It may never do so where the connection ends meanwhile.
    sent() {
        return this.#sent;
    }

    // Sends a message after the ones before it (the channel puts them in order). Encoding copies
    // the tensors' bytes before it returns; one that fails ends the channel. A request's `entry`
    // notes its bytes and when it started to leave.
    #transmit(header, tensors, entry = undefined) {
        const bytes = encodeMessage(header, tensors).then((message) => {
            if (entry) {
                entry.bytes = message.length;
            }
            return message;
        });
        // Handled here too: the channel awaits it only after the sends before it.
        bytes.catch(() => {});
        this.#sent = this.#channel[TRANSMIT](bytes, entry && (() => {
            entry.left = performance.now();
        }));
    }

    #receive(bytes) {
        const arrived = performance.now();
        let message;
        try {
            message = decodeMessage(bytes);
        } catch (error) {
            this.#end(`the other instance sent what is not a message (${error.message})`);
            return;
        }
        // Whatever the message holds, nothing is thrown into the application's receive(): what
        // cannot be used ends the connection, which fails the request it answered with the others.
        try {
            this.#settle(message, arrived, bytes.length);
        } catch (error) {
            message.tensors.forEach((tensor) => tensor.dispose());
            this.#end(`the other instance sent a message that cannot be used (${error?.message ?? error})`);
        }
    }

    // Settles the request that a decoded message answers, which `arrived` with `size` bytes.
    #settle({ header, tensors }, arrived, size) {
        if (header.type === "error" && header.re === null) {
            // A message that needed no answer failed: nothing after it can be trusted.
            tensors.forEach((tensor) => tensor.dispose());
            this.#end(`the other instance failed: ${String(header.error?.message)}`);
            return;
        }
        const pending = this.#pending.get(header.re);
        if (!pending) {
            tensors.forEach((tensor) => tensor.dispose());
            this.#end("the other instance answered a request that was not made");
            return;
        }
        // Made before the request leaves the list, so that it is failed if this throws.
        const failure = header.type === "error" ? errorOf(header.error) : null;
        this.#pending.delete(header.re);
        const there = [header.waited, header.seconds];
        if (pending.left !== null && there.every((seconds) => Number.isFinite(seconds) && seconds >= 0)) {
            const doubtful = this.#link.observe(pending.bytes + size, (arrived - pending.left) / 1000 - there[0] - there[1]);
            // A latency that this answer shows too long is measured again, by one ping at a time.
            if (doubtful && this.#pings === 0) {
                this.#ping();
            }
        }
        if (failure) {
            tensors.forEach((tensor) => tensor.dispose());
            pending.reject(failure);
        } else {
            pending.resolve({ header, tensors });
        }
    }

    // The error of a request on a connection that has ended.
    #unusable() {
        return new Error(`The connection to the other instance cannot be used: ${this.#ended}.`);
    }

    // Ends the connection: every request still waiting fails, and later ones do.
    #end(reason) {
        if (this.#ended !== null) {
            return;
        }
        this.#ended = reason;
        const error = this.#unusable();
        this.#pending.forEach(({ reject }) => reject(error));
        this.#pending.clear();
        this.#channel[END](reason);
    }
}
