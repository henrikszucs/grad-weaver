// Mock-up: this shows planned API. Channels, offerResources() and the "remote" backend are not
// implemented yet, so it does not run.
//
// Run this on the machine that trains, in Node or in a browser. It uses its own GPU together
// with the GPU that gpu-machine.mjs offers.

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

// create() fails here, with a list, if the other instance lacks an op or dtype this model uses.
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

try {
    await model.fit(dataset, { "epochs": 10 });
} catch (error) {
    if (!(error instanceof gw.errors.ResourceLostError)) {
        throw error;
    }
    // The connection dropped. The primary still holds the weights, so carry on without the peer.
    console.warn(`lost ${error.resource}, continuing locally`);
    await gw.backend.removeResource(error.resource);
    await model.fit(dataset, { "epochs": 10 });
}

await model.dispose();
socket.close();
