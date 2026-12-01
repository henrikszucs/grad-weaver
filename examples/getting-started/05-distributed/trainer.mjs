// Run this on the machine that trains, in Node or in a browser, once gpu-machine.mjs runs on the
// machine with the GPU (here "desktop.local"). It uses its own GPU together with that one, and
// goes on alone if the connection drops.
//
// Run it:  npm run build && node examples/getting-started/05-distributed/trainer.mjs

import gw from "gradweaver";

const token = "the secret both machines share";

// The application opens the connection, and GradWeaver talks through it.
// createChannel() is the shortcut for common connection types; gpu-machine.mjs shows the
// general form, which works with any transport.
const socket = new WebSocket(`ws://desktop.local:8470/?token=${encodeURIComponent(token)}`);
const channel = gw.backend.createChannel(socket);
channel.onClose = (reason) => console.warn(`connection to the desktop ended: ${reason ?? "closed"}`);

// A local resource and a remote one. From here on they are used in the same way.
await gw.backend.addResource({ "id": "local", "backend": "auto" });
await gw.backend.addResource({
    "id": "desktop",
    "backend": "remote",
    "options": { "channel": channel, "resource": "gpu0" }
});

const input = new gw.layers.Input({ "shape": [784] });
const hidden = new gw.layers.Dense({ "units": 128, "activation": "relu" }).connect(input);
const output = new gw.layers.Dense({ "units": 10 }).connect(hidden);

// create() fails here, with a list, if the other instance lacks an op this model uses (one of
// your own, or of a plugin, must be defined there too).
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam(),
    "resources": ["local", "desktop"]   // "local" is the primary: it applies the weight updates
});

const dataset = new gw.data.Dataset(async (item) => ({
    "x": new gw.data.Tensor(item.x, [784]),
    "y": new gw.data.Tensor(item.y, [10])
}), { "batch": 128 });
// Made-up samples: 784 numbers, and a one-hot class that the first ten of them decide.
for (let i = 0; i < 2048; i++) {
    const x = Array.from({ "length": 784 }, (_, k) => Math.sin(i * 0.37 + k * 0.11));
    const y = new Array(10).fill(0);
    y[x.slice(0, 10).indexOf(Math.max(...x.slice(0, 10)))] = 1;
    dataset.add({ x, y });
}

try {
    await model.fit(dataset, { "epochs": 10 });
} catch (error) {
    if (!(error instanceof gw.errors.ResourceLostError)) {
        throw error;
    }
    // The connection dropped. The primary still holds the weights of the last step that
    // finished: once the lost resource is removed, the model goes on without it.
    console.warn(`lost ${error.resource}, continuing locally`);
    await gw.backend.removeResource(error.resource);
    await model.fit(dataset, { "epochs": 10 });
}

await model.dispose();
socket.close();
