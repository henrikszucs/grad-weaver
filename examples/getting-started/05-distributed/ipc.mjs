// Training on a resource of another GradWeaver instance, here a child process: the child offers
// its fastest resource (its GPU where it has one), and the parent trains a model on it. The same
// file runs as both.
//
// Run it:  npm run build && node examples/getting-started/05-distributed/ipc.mjs
//
// The two talk through a Channel over a custom transport, Node's IPC between the processes.
// Nothing here is specific to IPC: any transport that delivers whole messages in order works the
// same way (pipes, WebRTC, a message queue). For a WebSocket, a Worker or a MessagePort,
// gw.backend.createChannel() does what ipcChannel() does here (see trainer.mjs).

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

// Random numbers from a seed (the mulberry32 generator), so that every run is the same.
function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

if (process.send) {
    // --- Child process: offer its fastest resource to the parent -----------------------------
    await gw.backend.addResource({ "id": "gpu0", "backend": "auto" });
    const channel = ipcChannel(process);
    // When the parent is done, free the resource, so that the process can end.
    channel.onClose = () => gw.backend.removeResource("gpu0");
    gw.backend.offerResources(channel, { "resources": ["gpu0"] });
} else {
    // --- Parent process: train on the child's resource ---------------------------------------
    // "advanced" serialization lets IPC carry binary data (Uint8Array) unchanged.
    const child = fork(import.meta.filename, { "serialization": "advanced" });

    // From here on, "child" is a resource like any other.
    const id = await gw.backend.addResource({
        "id": "child",
        "backend": "remote",
        "options": { "channel": ipcChannel(child), "resource": "gpu0" }
    });
    // It shows the dtypes of the child's device: float32, int32, uint32 and bool for a GPU.
    for (const resource of gw.backend.listResources()) {
        console.log(`resource "${resource.id}": ${resource.backend}, calculates in ${resource.dtypes.join(", ")}`);
    }

    // Made-up data: 8 numbers in, and 2 out that are a fixed mix of them plus a little noise.
    const random = randomNumbers(5);
    const mix = Array.from({ "length": 16 }, () => random() * 2 - 1);
    const samples = Array.from({ "length": 512 }, () => {
        const x = Array.from({ "length": 8 }, () => random() * 2 - 1);
        const y = [0, 1].map((out) => x.reduce((sum, value, k) => sum + value * mix[out * 8 + k], 0) + (random() - 0.5) * 0.02);
        return { x, y };
    });
    const dataset = new gw.data.Dataset(async (item) => ({
        "x": new gw.data.Tensor(item.x, [8]),
        "y": new gw.data.Tensor(item.y, [2])
    }), { "batch": 32 });
    dataset.add(...samples);

    const input = new gw.layers.Input({ "shape": [8] });
    const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu" }).connect(input);
    const output = new gw.layers.Dense({ "units": 2 }).connect(hidden);

    // The child compiles the model's steps for its own resource; the weights stay there.
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.MeanAbsoluteError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
        "resources": [id]
    });

    await model.fit(dataset, {
        "epochs": 10,
        "callbacks": {
            "onEpochEnd": (epoch, logs) => console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(5)}, mean absolute error ${logs.metrics.train[0].toFixed(4)}`)
        }
    });

    await model.dispose();
    await gw.backend.removeResource(id);
    // Ends the connection: the child frees its resource and exits.
    child.disconnect();
}
