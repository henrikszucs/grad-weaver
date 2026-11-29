// Save a model, checkpoint during training, load it again, reuse its weights in a new model
// (fine-tuning), and export it to PyTorch. Runs in Node.
//
// Run it:  npm run build && node examples/getting-started/03-save-load-finetune.mjs
//
// The files go to a new folder in the system's temporary folder.

import { createReadStream, createWriteStream } from "node:fs";
import { mkdir, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { finished } from "node:stream/promises";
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

// Writes every chunk to the file that export() names, inside a folder. close() resolves once
// everything is on disk.
async function fileWriter(folder) {
    await mkdir(folder, { "recursive": true });
    const streams = new Map();
    return {
        "write": (chunk, file) => {
            if (!streams.has(file)) {
                streams.set(file, createWriteStream(join(folder, file)));
            }
            streams.get(file).write(chunk);
        },
        "close": () => Promise.all([...streams.values()].map((stream) => finished(stream.end())))
    };
}

// Made-up data: 784 noisy "pixels", and the class among `classCount` that they hint at.
function makeDataset(classCount) {
    const dataset = new gw.data.Dataset(async (item) => ({
        "x": new gw.data.Tensor(item.x, [784]),
        "y": new gw.data.Tensor(item.y, [classCount])
    }), { "batch": 32, "shuffle": true });
    for (let i = 0; i < 128; i++) {
        const label = i % classCount;
        const x = Float32Array.from({ "length": 784 }, (_, pixel) => Math.random() * 0.2 + (pixel % classCount === label ? 0.5 : 0));
        const y = Float32Array.from({ "length": classCount }, (_, index) => (index === label ? 1 : 0));
        dataset.add({ x, y });
    }
    return dataset;
}

const folder = await mkdtemp(join(tmpdir(), "gradweaver-"));
console.log(`files go to ${folder}`);
const dataset = makeDataset(10);

// --- Train, with a checkpoint after every epoch ---------------------------------------------

const model = await buildModel(10);

await model.fit(dataset, {
    "epochs": 6,
    "callbacks": {
        // fit() waits for this callback. "optimizer: true" makes the file resumable.
        "onEpochEnd": async (epoch, logs) => {
            const writer = await fileWriter(join(folder, "checkpoints", `epoch-${epoch}`));
            await model.export(writer.write, { "optimizer": true });
            await writer.close();
            console.log(`epoch ${epoch}: loss ${logs.losses.train[0].toFixed(4)}, checkpoint saved`);
        }
    }
});

// --- Save the finished model ----------------------------------------------------------------

const saved = await fileWriter(join(folder, "saved"));
await model.export(saved.write);
await saved.close();

// --- Export it to PyTorch ---------------------------------------------------------------------

// Two files: model.py, a PyTorch module whose forward() computes what predict() does, and
// model.safetensors, its weights. In Python (with torch and safetensors installed):
//     from model import load
//     model = load("model.safetensors")
const pytorch = await fileWriter(join(folder, "pytorch"));
await model.export(pytorch.write, { "format": "pytorch" });
await pytorch.close();
console.log(`PyTorch module and weights in ${join(folder, "pytorch")}`);

const before = await model.evaluate(dataset);
await model.dispose();

// --- Load it again, for inference or more training ------------------------------------------

const loaded = await gw.model.load(createReadStream(join(folder, "saved", "model.gw")));
const after = await loaded.evaluate(dataset);
console.log(`loss before saving ${before.losses[0].toFixed(6)}, after loading ${after.losses[0].toFixed(6)}`);
await loaded.fit(dataset, { "epochs": 1 });
await loaded.dispose();

// --- Resume from a checkpoint, with a smaller learning rate ---------------------------------

const resumed = await gw.model.load(createReadStream(join(folder, "checkpoints", "epoch-3", "model.gw")), {
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.0001 })
});
const [resumedEpoch] = await resumed.fit(dataset, { "epochs": 1 });
console.log(`resumed from epoch 3: loss ${resumedEpoch.losses.train[0].toFixed(4)}`);
await resumed.dispose();

// --- Fine-tune: a new model with a different head, reusing the trained body -----------------

const fineTuned = await buildModel(3, { "freezeBody": true });
// Copies the variables whose names match ("body/kernel", "body/bias") and skips the rest.
await fineTuned.loadWeights(createReadStream(join(folder, "saved", "model.gw")), { "strict": false });
const history = await fineTuned.fit(makeDataset(3), { "epochs": 5 });
console.log(`fine-tuned head: loss ${history[history.length - 1].losses.train[0].toFixed(4)}`);
await fineTuned.dispose();
