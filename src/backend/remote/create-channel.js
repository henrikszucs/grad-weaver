// Public gw.backend.createChannel(): a Channel (channel.js) for a common kind of connection, which
// sets `send`, hands the channel every message that arrives, and closes it when the connection
// ends: a WebSocket (a browser's, Node's, or one of the "ws" package, in binary mode), or a Worker
// or MessagePort (in a browser or in Node). A WebSocket that is still opening holds the messages
// until it is open.

import { Channel } from "./channel.js";

// WebSocket readyState values.
const CONNECTING = 0;
const OPEN = 1;

// Listens to an event of a source with addEventListener() (browsers, Node's EventTargets) or on()
// (Node's EventEmitters: the "ws" package, worker_threads); `handle` gets the event's data.
function listen(source, type, handle) {
    if (typeof source.addEventListener === "function") {
        source.addEventListener(type, (event) => handle(type === "message" ? event.data : event));
    } else if (typeof source.on === "function") {
        source.on(type, handle);
    } else {
        throw new TypeError("createChannel() needs a WebSocket, a Worker or a MessagePort.");
    }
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

function webSocketChannel(socket) {
    // Binary messages as ArrayBuffers (in a browser; the "ws" package gives Buffers, which are
    // Uint8Arrays, or fragments, which the channel joins).
    if ("binaryType" in socket && typeof socket.addEventListener === "function") {
        socket.binaryType = "arraybuffer";
    }
    const ready = opened(socket);
    // Handled where a send awaits it.
    ready.catch(() => {});
    const channel = new Channel({
        "send": async (bytes) => {
            await ready;
            await new Promise((resolve, reject) => {
                if (typeof socket.addEventListener === "function") {
                    socket.send(bytes);
                    resolve();
                } else {
                    // The "ws" package tells when the message has been handed over.
                    socket.send(bytes, (error) => (error ? reject(error) : resolve()));
                }
            });
        },
        "close": () => socket.close()
    });
    listen(socket, "message", (data) => channel.receive(data));
    listen(socket, "close", () => channel.close("the WebSocket closed"));
    return channel;
}

function portChannel(port) {
    // Nothing is closed when the channel ends: closing a worker's own scope (self) would end the
    // worker, and a port may carry other messages. That is the application's decision.
    const channel = new Channel({
        // The message is a new Uint8Array of the library's: its memory moves to the other side.
        "send": (bytes) => port.postMessage(bytes, [bytes.buffer])
    });
    listen(port, "message", (data) => channel.receive(data));
    // The other side ended: a port whose other end closed, a Node worker that exited.
    listen(port, "close", () => channel.close("the other side closed"));
    listen(port, "exit", () => channel.close("the worker exited"));
    // A MessagePort listened to with addEventListener() delivers only once started.
    port.start?.();
    return channel;
}

/**
 * A Channel over a WebSocket (a browser's, Node's or the "ws" package's), a Worker or a
 * MessagePort. The connection may still be opening.
 */
export function createChannel(source) {
    if (source === null || typeof source !== "object") {
        throw new TypeError("createChannel() needs a WebSocket, a Worker or a MessagePort.");
    }
    if (typeof source.postMessage === "function") {
        return portChannel(source);
    }
    if (typeof source.send === "function" && "readyState" in source) {
        return webSocketChannel(source);
    }
    throw new TypeError("createChannel() needs a WebSocket, a Worker or a MessagePort; for another connection, make a gw.backend.Channel with { send } and call its receive().");
}
