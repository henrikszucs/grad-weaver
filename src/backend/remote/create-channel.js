// Public gw.backend.createChannel(): a Channel (channel.js) for a common kind of connection, which
// sets `send`, hands the channel every message that arrives, and closes it when the connection
// ends: a WebSocket (a browser's, Node's, or one of the "ws" package, in binary mode), or a Worker
// or MessagePort (in a browser or in Node). A WebSocket that is still opening holds the messages
// until it is open. An "error" of the connection ends the channel, with what it says. A Worker or
// a port outlives its channel, so the channel stops listening to it as it ends.

import { Channel, ENDED } from "./channel.js";

// WebSocket readyState values.
const CONNECTING = 0;
const OPEN = 1;

// Listens to an event of a source with addEventListener() (browsers, Node's EventTargets) or on()
// (Node's EventEmitters: the "ws" package, worker_threads); `handle` gets the event's data.
// Returns the function that stops listening.
function listen(source, type, handle) {
    if (typeof source.addEventListener === "function") {
        const listener = (event) => handle(type === "message" ? event.data : event);
        source.addEventListener(type, listener);
        return () => source.removeEventListener?.(type, listener);
    }
    if (typeof source.on === "function") {
        source.on(type, handle);
        return () => source.off?.(type, handle);
    }
    throw new TypeError("createChannel() needs a WebSocket, a Worker or a MessagePort.");
}

// What an "error" event says, for a channel's reason: an Error's message (Node's emitters give
// the error itself, a worker's ErrorEvent has `message`), or nothing (a browser's WebSocket).
function saidBy(error) {
    const message = error?.message ?? error?.error?.message;
    return typeof message === "string" && message !== "" ? `: ${message}` : "";
}

// Resolves once a WebSocket is open (at once if it is), rejects if it closes first.
function opened(socket) {
    if (socket.readyState === OPEN) {
        return Promise.resolve();
    }
    if (socket.readyState !== CONNECTING) {
        return Promise.reject(new Error("The WebSocket is closed."));
    }
    return new Promise((resolve, reject) => {
        listen(socket, "open", () => resolve());
        listen(socket, "close", () => reject(new Error("The WebSocket closed before it opened.")));
    });
}

function webSocketChannel(socket, partSize) {
    // Binary messages as ArrayBuffers (a browser's socket, and the "ws" package's; an emitter
    // without addEventListener() gives Buffers, which are Uint8Arrays, or fragments, which the
    // channel joins).
    if ("binaryType" in socket && typeof socket.addEventListener === "function") {
        socket.binaryType = "arraybuffer";
    }
    const ready = opened(socket);
    // Handled where a send awaits it.
    ready.catch(() => {});
    const channel = new Channel({
        "send": async (bytes) => {
            await ready;
            if (typeof socket.on === "function") {
                // The "ws" package's socket, an emitter (with addEventListener() too), tells when
                // the message has been handed over, or what failed.
                await new Promise((resolve, reject) => socket.send(bytes, (error) => (error ? reject(error) : resolve())));
            } else {
                socket.send(bytes);
            }
        },
        "close": () => socket.close(),
        partSize
    });
    listen(socket, "message", (data) => channel.receive(data));
    listen(socket, "close", () => channel.close("the WebSocket closed"));
    // Listened to, so that an emitter's "error" (the "ws" package's, on a connection that is
    // reset) is not an uncaught exception of the application; the channel ends with what it says.
    listen(socket, "error", (error) => channel.close(`the WebSocket failed${saidBy(error)}`));
    return channel;
}

function portChannel(port, partSize) {
    // Nothing is closed when the channel ends: closing a worker's own scope (self) would end the
    // worker, and a port may carry other messages. That is the application's decision.
    const channel = new Channel({
        // The message is a new Uint8Array of the library's: its memory moves to the other side.
        "send": (bytes) => port.postMessage(bytes, [bytes.buffer]),
        partSize
    });
    const heard = [
        listen(port, "message", (data) => channel.receive(data)),
        // The other side ended: a port whose other end closed, a Node worker that exited.
        listen(port, "close", () => channel.close("the other side closed")),
        listen(port, "exit", () => channel.close("the worker exited")),
        // An error the worker did not catch (in Node the worker ends; unheard, it would end the
        // application too), or a port's.
        listen(port, "error", (error) => channel.close(`the other side failed${saidBy(error)}`))
    ];
    // The port is the application's again once the channel has ended: a channel that went on
    // listening would keep a Node port (and so its process) alive, and take the errors of a
    // worker that the application uses on.
    channel[ENDED] = () => heard.forEach((stop) => stop());
    // A MessagePort listened to with addEventListener() delivers only once started.
    port.start?.();
    return channel;
}

/**
 * A Channel over a WebSocket (a browser's, Node's or the "ws" package's), a Worker or a
 * MessagePort. The connection may still be opening. `options.partSize` as a Channel's.
 */
export function createChannel(source, options = {}) {
    if (source === null || typeof source !== "object") {
        throw new TypeError("createChannel() needs a WebSocket, a Worker or a MessagePort.");
    }
    if (typeof source.postMessage === "function") {
        return portChannel(source, options?.partSize);
    }
    if (typeof source.send === "function" && "readyState" in source) {
        return webSocketChannel(source, options?.partSize);
    }
    throw new TypeError("createChannel() needs a WebSocket, a Worker or a MessagePort; for another connection, make a gw.backend.Channel with { send } and call its receive().");
}
