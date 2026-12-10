// Edge cases of the channels of remote resources (src/backend/remote/), each a bug that was fixed.

import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { TRANSMIT } from "../../../src/backend/remote/channel.js";

const settled = () => new Promise((resolve) => setImmediate(resolve));

test("a socket of the \"ws\" package, which has addEventListener() too, tells the channel when each message was handed over", async () => {
    // As the "ws" package's WebSocket is: an emitter, with addEventListener() beside on(), whose
    // send() takes a callback, called once the message is written (or with what failed).
    const done = [];
    const socket = Object.assign(new EventEmitter(), {
        "readyState": 1,
        "binaryType": "nodebuffer",
        "sent": [],
        "send": (bytes, callback) => {
            socket.sent.push(bytes[0]);
            done.push(callback);
        },
        "close": () => {}
    });
    socket.addEventListener = (type, listener) => socket.on(type, (data) => listener(type === "message" ? { data } : data));
    const channel = gw.backend.createChannel(socket);
    const reasons = [];
    channel.onClose = (reason) => reasons.push(reason);
    channel[TRANSMIT](Uint8Array.of(1));
    channel[TRANSMIT](Uint8Array.of(2));
    channel[TRANSMIT](Uint8Array.of(3));
    await settled();
    // The second message waits until the socket has written the first.
    assert.deepEqual(socket.sent, [1]);
    assert.equal(typeof done[0], "function");
    done[0]();
    await settled();
    assert.deepEqual(socket.sent, [1, 2]);
    // A send that fails ends the channel, and the messages after it are not sent.
    done[1](new Error("write EPIPE"));
    await settled();
    assert.equal(channel.closed, true);
    assert.deepEqual(reasons, ["sending failed: write EPIPE"]);
    assert.deepEqual(socket.sent, [1, 2]);
});
