// A network trained in PyTorch, carried on in GradWeaver: its weights loaded from a safetensors
// file, its predictions checked against PyTorch's, and then fine-tuned on the signals of a new
// sensor, which it tells apart badly at first. Runs in Node.
//
// Run it:  node examples/getting-started/12-from-pytorch/main.mjs
//
// train.py made the two files it reads: model.safetensors (the weights) and check.json (a few
// signals and the scores PyTorch gave them). They are committed, so PyTorch is not needed here.

import { readFile } from "node:fs/promises";
import gw from "gradweaver";

const STEPS = 64;
const KINDS = ["sine", "square", "sawtooth"];
const here = (name) => new URL(name, import.meta.url);

// --- The network, built again -----------------------------------------------------------------

// The same layers as train.py's nn.Sequential, with the settings that PyTorch's differ in:
// - nn.Conv1d(1, 16, 5, padding=2) pads 2 steps on each side, which "same" is for a kernel of 5;
// - nn.BatchNorm1d uses an epsilon of 1e-5, where BatchNormalization's default is 0.001;
// - PyTorch's signals are channels first, [signals, 1, 64]; ours are channels last, [64, 1].
// The names are ours to choose; `names` below tells the file's key of each.
function network() {
    const signal = new gw.layers.Input({ "shape": [STEPS, 1] });
    let x = signal;
    for (const index of [1, 2]) {
        x = new gw.layers.Conv1D({ "filters": 16, "kernelSize": 5, "padding": "same", "name": `conv${index}` }).connect(x);
        x = new gw.layers.BatchNormalization({ "epsilon": 1e-5, "name": `norm${index}` }).connect(x);
        x = new gw.layers.ReLU().connect(x);
    }
    x = new gw.layers.GlobalAveragePooling1D().connect(x);
    const scores = new gw.layers.Dense({ "units": KINDS.length, "name": "scores" }).connect(x);
    return gw.model.create({
        "inputs": [signal],
        "outputs": [scores],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.SparseCategoricalAccuracy({ "name": "accuracy" })],
        // Adam as train.py's torch.optim.Adam, its rules and defaults ("form": "pytorch"), at a
        // smaller learning rate: fine-tuning adjusts trained weights, it does not start over.
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001, "form": "pytorch" })
    });
}

// The keys of an nn.Sequential are its modules' places: "0.weight", "1.running_mean", ...
// (ReLU, pooling and Flatten hold no weights). "layout": "pytorch" converts each from the layout
// of the module that does its layer's work: a Conv1d's weight [out, in, size] becomes
// [size, in, out], a Linear's [out, in] is transposed, BatchNorm's running_mean and running_var
// become movingMean and movingVariance. Every weight of the model must be in the file, and every
// tensor of the file in the model (but num_batches_tracked), or importWeights() lists what differs:
// { "strict": false } copies only what matches, to give a network a new head, say.
const NAMES = { "conv1": "0", "norm1": "1", "conv2": "3", "norm2": "4", "scores": "8" };

const model = await network();
await model.importWeights(await readFile(here("model.safetensors")), { "layout": "pytorch", "names": NAMES });

// --- Checked against PyTorch ------------------------------------------------------------------

// Equal weights compute the same only with the same settings: compare a few predictions before
// relying on the copy. They differ in the last digits, as two libraries sum in other orders.
const check = JSON.parse(await readFile(here("check.json"), "utf8"));
{
    using signals = new gw.data.Tensor(check.signals.flat(), [check.signals.length, STEPS, 1]);
    using scores = await model.predict(signals);
    const ours = Array.from(await scores.data());
    const largest = Math.max(...check.scores.flat().map((value, index) => Math.abs(value - ours[index])));
    console.log(`Scores of ${check.signals.length} signals beside PyTorch's: they differ by ${largest.toExponential(1)} at most`);
}

// --- The signals ------------------------------------------------------------------------------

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
const random = randomNumbers(5);
const uniform = (low, high) => low + (high - low) * random();
const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

// The signals train.py trained on: a kind, 2 to 6 cycles in 64 steps, a phase, an amplitude of
// 0.5 to 1.5 and noise of 0.1. The new sensor is weaker (an amplitude of 0.3 to 0.8), noisier
// (0.2), and drifts: its signals sit on a slope that the old sensor never had.
const OLD = { "amplitude": [0.5, 1.5], "noise": 0.1, "drift": 0 };
const NEW = { "amplitude": [0.3, 0.8], "noise": 0.2, "drift": 1 };
function makeSignals(count, sensor) {
    return Array.from({ "length": count }, () => {
        const kind = Math.floor(random() * KINDS.length);
        const cycles = uniform(2, 6);
        const phase = random();
        const amplitude = uniform(...sensor.amplitude);
        const start = uniform(-1, 1) * sensor.drift;
        const end = uniform(-1, 1) * sensor.drift;
        const values = Array.from({ "length": STEPS }, (_, step) => {
            const turns = cycles * step / STEPS + phase;
            const fraction = turns - Math.floor(turns);
            const wave = [Math.sin(2 * Math.PI * turns), fraction < 0.5 ? 1 : -1, 2 * fraction - 1][kind];
            return amplitude * wave + sensor.noise * normal() + start + (end - start) * step / STEPS;
        });
        return { values, kind };
    });
}
function makeDataset(samples, shuffle = false) {
    const dataset = new gw.data.Dataset(async ({ values, kind }) => ({
        "x": new gw.data.Tensor(values, [STEPS, 1]),
        "y": new gw.data.Tensor([kind], [], { "dtype": "int32" })
    }), { "batch": 32, shuffle, "seed": 1 });
    dataset.add(...samples);
    return dataset;
}
const accuracyOn = async (network, samples) => (await network.evaluate(makeDataset(samples))).metrics[0];

const oldTest = makeSignals(1000, OLD);
const newTraining = makeSignals(300, NEW);
const newTest = makeSignals(1000, NEW);
const percent = (value) => `${(100 * value).toFixed(1)}%`;
console.log(`\nAs PyTorch trained it: ${percent(await accuracyOn(model, oldTest))} of the old sensor's signals told apart, ${percent(await accuracyOn(model, newTest))} of the new one's`);

// --- Fine-tuned on the new sensor -------------------------------------------------------------

// The network PyTorch trained gets about three in four of the new sensor's signals right. 300 of
// them are too few to train such a network well from the start, but enough to adjust one that
// already tells the kinds apart: fine-tuned, it gets more than nine in ten right, and still nearly
// all of the old sensor's. Every layer trains (none is frozen); BatchNormalization learns the new
// sensor's averages too.
await model.fit(makeDataset(newTraining, true), { "epochs": 30 });
console.log(`Fine-tuned on 300 new signals: ${percent(await accuracyOn(model, newTest))} of the new sensor's, ${percent(await accuracyOn(model, oldTest))} of the old one's`);

// The same network from its first weights, on the same 300 signals and for as long, does no
// better than PyTorch's did without seeing the new sensor at all.
const fresh = await network();
await fresh.fit(makeDataset(newTraining, true), { "epochs": 30 });
console.log(`Trained on them from the start: ${percent(await accuracyOn(fresh, newTest))} of the new sensor's`);

// The fine-tuned network can go back to PyTorch: model.export() with { "format": "pytorch" }
// writes a PyTorch module and its weights (03-save-load-finetune.mjs). Its weights there are
// named by our layers, and its signals channels last, so it is a module of its own, not train.py's.
await fresh.dispose();
await model.dispose();
