// Mock-up: this shows the planned API. The library is not implemented yet, so it does not run.
//
// Save a model, checkpoint during training, load it again, export it to PyTorch,
// and reuse its weights in a new model (fine-tuning). Runs in Node.

import { createReadStream, createWriteStream } from "node:fs";
import gw from "gradweaver";

function buildModel(classCount, { freezeBody = false } = {}) {
    const input = new gw.layers.Input({ "shape": [784] });
    // Layers are named, so their saved weights can be found again.
    const body = new gw.layers.Dense({
        "units": 128,
        "activation": "relu",
        "name": "body",
        "trainable": !freezeBody
    }).connect(input);
    const head = new gw.layers.Dense({ "units": classCount, "name": `head_${classCount}` }).connect(body);

    return gw.model.create({
        "inputs": [input],
        "outputs": [head],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });
}

// Writes every chunk to the file named by export(), inside a folder.
function fileWriter(folder) {
    const streams = new Map();
    return {
        "write": (chunk, file) => {
            if (!streams.has(file)) {
                streams.set(file, createWriteStream(`${folder}/${file}`));
            }
            streams.get(file).write(chunk);
        },
        "close": () => streams.forEach((stream) => stream.end())
    };
}

const dataset = new gw.data.Dataset(async (item) => ({
    "x": new gw.data.Tensor(item.x, [784]),
    "y": new gw.data.Tensor(item.y, [item.y.length])
}), { "batch": 32 });

// --- Train, with a checkpoint after every epoch ---------------------------------------------

const model = await buildModel(10);

await model.fit(dataset, {
    "epochs": 20,
    "callbacks": {
        // fit() waits for this callback. "optimizer: true" makes the file resumable.
        "onEpochEnd": async (epoch) => {
            const writer = fileWriter(`checkpoints/epoch-${epoch}`);
            await model.export(writer.write, { "optimizer": true });
            writer.close();
        }
    }
});

// --- Save the finished model ----------------------------------------------------------------

const saved = fileWriter("saved");
await model.export(saved.write);
saved.close();

// --- Export to PyTorch: a Python module plus a safetensors file -----------------------------

const pytorch = fileWriter("pytorch");
await model.export(pytorch.write, { "format": "pytorch" });
pytorch.close();

await model.dispose();

// --- Load it again, for inference or more training ------------------------------------------

const loaded = await gw.model.load(createReadStream("saved/model.gw"));
await loaded.fit(dataset, { "epochs": 1 });
await loaded.dispose();

// --- Resume from a checkpoint, with a smaller learning rate ---------------------------------

const resumed = await gw.model.load(createReadStream("checkpoints/epoch-12/model.gw"), {
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.0001 })
});
await resumed.dispose();

// --- Fine-tune: a new model with a different head, reusing the trained body -----------------

const fineTuned = await buildModel(3, { "freezeBody": true });
// Copies the variables whose names match ("body/kernel", "body/bias") and skips the rest.
await fineTuned.loadWeights(createReadStream("saved/model.gw"), { "strict": false });
await fineTuned.fit(dataset, { "epochs": 5 });
await fineTuned.dispose();
