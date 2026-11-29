// Mock-up: this shows planned API. Channels, offerResources() and the "remote" backend are not
// implemented yet, so it does not run.
//
// A Channel over a custom transport: Node's IPC between a parent and a child process.
// The same file runs as both. The child owns the GPU; the parent trains on it.
// Nothing here is specific to IPC: any transport that delivers whole messages in order works
// the same way (pipes, WebRTC, a message queue).

import { fork } from "node:child_process";
import gw from "gradweaver";

// Builds a Channel on anything with send() and on("message"), such as a process.
function ipcChannel(endpoint) {
    const channel = new gw.backend.Channel({
        // Tell the channel how to send. Resolving the Promise tells GradWeaver the message
        // has been handed over, so it can send the next one.
        "send": (bytes) => new Promise((resolve, reject) => {
            endpoint.send(bytes, (error) => (error ? reject(error) : resolve()));
        }),
        "close": () => endpoint.disconnect()
    });
    // Hand the channel everything that arrives, and tell it when the connection ends.
    endpoint.on("message", (bytes) => channel.receive(bytes));
    endpoint.on("disconnect", () => channel.close("process disconnected"));
    return channel;
}

if (process.send) {
    // --- Child process: offer the GPU to the parent -----------------------------------------
    await gw.backend.addResource({ "id": "gpu0", "backend": "auto" });
    gw.backend.offerResources(ipcChannel(process), { "resources": ["gpu0"] });
} else {
    // --- Parent process: train on the child's GPU -------------------------------------------
    // "advanced" serialization lets IPC carry binary data (Uint8Array) unchanged.
    const child = fork(import.meta.filename, { "serialization": "advanced" });

    await gw.backend.addResource({
        "id": "child-gpu",
        "backend": "remote",
        "options": { "channel": ipcChannel(child), "resource": "gpu0" }
    });

    const input = new gw.layers.Input({ "shape": [784] });
    const output = new gw.layers.Dense({ "units": 10 }).connect(input);

    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam(),
        "resources": ["child-gpu"]
    });

    const dataset = new gw.data.Dataset(async (item) => ({
        "x": new gw.data.Tensor(item.x, [784]),
        "y": new gw.data.Tensor(item.y, [10])
    }), { "batch": 64 });

    await model.fit(dataset, { "epochs": 10 });
    await model.dispose();
    child.disconnect();
}
