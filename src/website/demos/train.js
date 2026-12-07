// Trains the networks of the website's demos and writes their weights
// (docs/website/demos/models/<name>.gw), which the page loads: the classifiers of MNIST and of
// Fashion-MNIST, on all 60,000 training images, and the diffusion network of Fashion-MNIST.
// The networks are the page's own (docs/website/js/demos/networks.js). It trains on the CPU
// ("wasm", one thread per core by default); the diffusion network takes the longest.
//
//     node src/website/demos/train.js mnist|fashion-mnist|diffusion [--epochs n] [--threads n]

import { mkdir, writeFile } from "node:fs/promises";
import { availableParallelism } from "node:os";
import { dirname, join } from "node:path";
import { parseArgs } from "node:util";
import gw from "../../index.js";
import { loadFashionMnist, loadMnist } from "../../../datasets/index.mjs";
import { noised, normalFrom, randomFrom } from "../../../docs/website/js/demos/diffusion.js";
import { classifiedImages, createClassifier, createDenoiser, PIXELS, SIZE } from "../../../docs/website/js/demos/networks.js";

const FOLDER = join(dirname(import.meta.filename), "../../../docs/website/demos/models");
const DEFAULT_EPOCHS = { "mnist": 4, "fashion-mnist": 6, "diffusion": 20 };

const { values, positionals } = parseArgs({
    "allowPositionals": true,
    "options": { "epochs": { "type": "string" }, "threads": { "type": "string" } }
});
const [name] = positionals;
if (!(name in DEFAULT_EPOCHS)) {
    throw new Error("Name the network: mnist, fashion-mnist or diffusion.");
}
const epochs = Number(values.epochs ?? DEFAULT_EPOCHS[name]);
const threads = Number(values.threads ?? availableParallelism());

const dataset = await (name === "mnist" ? loadMnist() : loadFashionMnist());
const resource = await gw.backend.addResource({ "backend": "wasm", "options": { threads } });

// Training samples of the diffusion network: each image noised to a random step, with its kind
// or none, anew in every epoch, from a fixed seed.
function noisedImages(part) {
    const uniform = randomFrom(1);
    const normal = normalFrom(uniform);
    const samples = new gw.data.Dataset(async (index) => {
        const pixels = part.images.subarray(index * PIXELS, (index + 1) * PIXELS);
        const { image, step, kind, noise } = noised(pixels, part.labels[index], uniform, normal);
        return {
            "x": [new gw.data.Tensor(image, [SIZE, SIZE, 1]), new gw.data.Tensor([step], [1]), new gw.data.Tensor([kind], [1])],
            "y": new gw.data.Tensor(noise, [SIZE, SIZE, 1])
        };
    }, { "batch": 64, "shuffle": true, "concurrency": 8 });
    samples.add(...Array.from({ "length": part.count }, (_, index) => index));
    return samples;
}

// Saves the model after every epoch, so that a long training can be stopped and still leave
// weights, as int8: a quarter of the size. The diffusion network's estimates of the noise are
// 0.8% further off with them, and its pictures as good.
async function save(model) {
    const chunks = [];
    await model.export((chunk) => {
        chunks.push(chunk.slice());
    }, { "quantize": "int8" });
    await mkdir(FOLDER, { "recursive": true });
    const bytes = Buffer.concat(chunks);
    await writeFile(join(FOLDER, `${name}.gw`), bytes);
    return bytes.length;
}

const model = await (name === "diffusion" ? createDenoiser(gw, [resource]) : createClassifier(gw, [resource]));
const training = name === "diffusion" ? noisedImages(dataset.train) : classifiedImages(gw, dataset.train, dataset.train.count, { "shuffle": true });
const started = performance.now();
console.log(`${name}: ${epochs} epochs on "wasm" with ${threads} threads`);
await model.fit(training, {
    epochs,
    "callbacks": {
        "onEpochEnd": async (epoch, logs) => {
            const bytes = await save(model);
            const minutes = ((performance.now() - started) / 60000).toFixed(1);
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(4)}, ${minutes} min, saved ${(bytes / 1e3).toFixed(0)} kB`);
        }
    }
});
if (name !== "diffusion") {
    const { metrics } = await model.evaluate(classifiedImages(gw, dataset.test, dataset.test.count));
    console.log(`test accuracy: ${(metrics[0] * 100).toFixed(2)}%`);
}
await model.dispose();
await gw.backend.removeResource(resource);
