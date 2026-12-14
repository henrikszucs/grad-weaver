// Run this in Node on the machine that has the GPU, then trainer.mjs on the machine that trains.
// It offers the GPU to whoever connects with the token. GradWeaver does no networking itself:
// this application opens the connection (here with the "ws" package, which is not a dependency
// of GradWeaver: npm install ws) and decides who may connect.
//
// Run it:  node examples/getting-started/05-distributed/gpu-machine.mjs

import { WebSocketServer } from "ws";
import gw from "gradweaver";

const token = "the secret both machines share";

await gw.backend.addResource({ "id": "gpu0", "backend": "webgpu" });

const server = new WebSocketServer({ "port": 8470 });

server.on("connection", (socket, request) => {
    // Access control is the application's job.
    if (new URL(request.url, "ws://localhost").searchParams.get("token") !== token) {
        socket.close();
        return;
    }

    // A Channel works with any transport: tell it how to send, and hand it what arrives.
    // (For a WebSocket, gw.backend.createChannel(socket) does these steps; see trainer.mjs.)
    // send() resolves once the socket has taken the bytes: GradWeaver waits for that before it
    // sends the next message, and before a step on a CPU of this machine would hold the thread.
    const channel = new gw.backend.Channel({
        "send": (bytes) => new Promise((resolve, reject) => socket.send(bytes, (error) => (error ? reject(error) : resolve()))),
        "close": () => socket.close(),
        "onClose": (reason) => console.log(`peer disconnected: ${reason ?? "connection closed"}`)
    });
    socket.on("message", (data) => channel.receive(data));
    socket.on("close", () => channel.close());

    gw.backend.offerResources(channel, { "resources": ["gpu0"] });
});
