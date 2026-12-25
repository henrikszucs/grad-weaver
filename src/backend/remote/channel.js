// Public gw.backend.Channel: a connection to another GradWeaver instance, independent of the
// transport (see "Phase 4" in docs/plans/2026-11-27-desktop-gpu-acceleration.md). The library does
// no networking itself: the application opens the connection, tells the channel how to send
// (`send`), and hands it every message that arrives (`receive()`), whole and in order. With a
// `partSize`, a longer message is sent in parts (parts.js), which the other side's channel puts
// together again. Inside the library, one side of the conversation listens on a channel
// (connection.js on the side that trains, peer.js on the side that offers resources), through
// symbols that are not public.

import { requireOptions } from "../../core/options.js";
import { cutMessage, isPart, PartJoiner, SMALLEST_PART } from "./parts.js";

// What the library uses a channel with: its messages out, who listens to those that come in,
// ending it, ending it over something the other side sent that cannot be used, and what
// createChannel() has to undo once it has ended (a function, called once).
export const TRANSMIT = Symbol("transmit");
export const LISTEN = Symbol("listen");
export const END = Symbol("end");
export const FAIL = Symbol("fail");
export const ENDED = Symbol("ended");

// Bytes from what a transport delivers: a Uint8Array (a Node Buffer is one), an ArrayBuffer, a
// view of another type, or the fragments of a message (the "ws" package's).
function bytesOf(data) {
    if (data instanceof Uint8Array) {
        return data;
    }
    if (data instanceof ArrayBuffer || (typeof SharedArrayBuffer === "function" && data instanceof SharedArrayBuffer)) {
        return new Uint8Array(data);
    }
    if (ArrayBuffer.isView(data)) {
        return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    }
    if (Array.isArray(data) && data.every((part) => part instanceof Uint8Array)) {
        const whole = new Uint8Array(data.reduce((sum, part) => sum + part.length, 0));
        let offset = 0;
        for (const part of data) {
            whole.set(part, offset);
            offset += part.length;
        }
        return whole;
    }
    throw new TypeError("A channel receives messages as bytes: a Uint8Array or an ArrayBuffer.");
}

export class Channel {
    // The application's functions, which it may replace at any time.
    send;
    onClose;
    onError;
    // Called once when the library ends the channel, so that the application closes its
    // connection.
    #closeConnection;
    #closed = false;
    // The messages sent so far, one after the other: each waits for the previous send().
    #sending = Promise.resolve();
    // { message(bytes), closed(reason) } of the library's side, and what arrived before it listened.
    #listener = null;
    #early = [];
    // The largest message sent whole, or Infinity; the messages sent in parts so far; and the
    // parts of a message that is arriving.
    #partSize;
    #cut = 0;
    #joiner = new PartJoiner();
    [ENDED] = null;

    /**
     * @param options
     * - send(bytes):     sends one message; the library waits for a returned Promise before it
     *                    sends the next one
     * - close():         optional: the library ended the channel, so the application can close
     *                    its connection
     * - onClose(reason): optional: the channel has ended, from either side
     * - onError(error):  optional: the other instance sent something the library cannot use
     * - partSize:        optional: the most bytes send() is given at once; longer messages go
     *                    in parts
     */
    constructor(options) {
        if (options === null || typeof options !== "object" || typeof options.send !== "function") {
            throw new TypeError("A Channel needs { send(bytes) }: how to send a message to the other instance.");
        }
        const { partSize = Infinity } = requireOptions(options, ["send", "close", "onClose", "onError", "partSize"], "The options of a Channel");
        if (partSize !== Infinity && (!Number.isSafeInteger(partSize) || partSize < SMALLEST_PART)) {
            throw new TypeError(`A Channel's "partSize" must be a whole number of bytes, at least ${SMALLEST_PART}.`);
        }
        this.#partSize = partSize;
        this.send = options.send;
        this.onClose = options.onClose;
        this.onError = options.onError;
        this.#closeConnection = options.close;
    }

    get closed() {
        return this.#closed;
    }

    get partSize() {
        return this.#partSize;
    }

    /** The application calls this for every message that arrives, whole and in order. */
    receive(bytes) {
        if (this.#closed) {
            return;
        }
        let message;
        try {
            message = bytesOf(bytes);
        } catch (error) {
            this[FAIL](error);
            return;
        }
        if (isPart(message)) {
            try {
                message = this.#joiner.take(message);
            } catch (error) {
                this[FAIL](error);
                return;
            }
            if (message === null) {
                return;
            }
        }
        if (this.#listener === null) {
            this.#early.push(message);
        } else {
            this.#listener.message(message);
        }
    }

    /**
     * Ends the channel: the application calls this when its connection has ended, or to end the
     * channel itself. Safe to call more than once.
     */
    close(reason) {
        if (this.#closed) {
            return;
        }
        this.#closed = true;
        this.#early = [];
        try {
            this[ENDED]?.();
            this.#listener?.closed(reason);
        } finally {
            this.onClose?.(reason);
        }
    }

    // The library ends the channel: the application's `close` is called, so that it closes its
    // connection, then the channel ends as close() ends it.
    [END](reason) {
        if (this.#closed) {
            return;
        }
        try {
            this.#closeConnection?.();
        } finally {
            this.close(reason);
        }
    }

    // Reports what the other side sent that cannot be used, and ends the channel.
    [FAIL](error) {
        if (this.#closed) {
            return;
        }
        try {
            this.onError?.(error);
        } finally {
            this[END](error.message);
        }
    }

    // Sends a message (its bytes, or a Promise of them) after the ones before it, in parts where it
    // is longer than partSize; `leaving()` is called as it starts to leave. A message that cannot
    // be made or sent ends the channel.
    [TRANSMIT](bytes, leaving = undefined) {
        this.#sending = this.#sending.then(async () => {
            try {
                const message = await bytes;
                if (this.#closed) {
                    return;
                }
                leaving?.();
                if (message.length <= this.#partSize) {
                    await this.send(message);
                    return;
                }
                for (const part of cutMessage(message, this.#partSize, this.#cut++)) {
                    if (this.#closed) {
                        return;
                    }
                    await this.send(part);
                }
            } catch (error) {
                this[END](`sending failed: ${error?.message ?? error}`);
            }
        });
        return this.#sending;
    }

    // The library's side of the conversation; messages that came before it are handed over.
    [LISTEN](listener) {
        if (this.#listener !== null) {
            throw new Error("This channel is in use already: a channel connects two instances, for one purpose.");
        }
        this.#listener = listener;
        const early = this.#early;
        this.#early = [];
        early.forEach((message) => listener.message(message));
        if (this.#closed) {
            listener.closed("closed before it was used");
        }
    }
}
