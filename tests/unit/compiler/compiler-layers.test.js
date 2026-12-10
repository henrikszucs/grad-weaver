// The layers of reshaping, merging, activation, normalization, noise, TimeDistributed, the
// convolution layers, the recurrent layers and the attention variants in whole models compiled
// for the CPU backend: they train exactly like the interpreter, random draws included.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import "../../../src/backend/js/index.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel, LEARNING_RATE, RANDOM_STEP } from "../../../src/model/build/index.js";
import { CPU } from "../../helpers/helpers.js";

const L = gw.layers;
const device = await CPU.module.createDevice({ "resource": "test-device" });

// Trains the model of `inputs` and `outputs` for 12 steps of batches of 5 and 3, compiled and in
// the interpreter, and compares every fetch and, at the end, every variable bit for bit.
function trainsExactly(inputs, outputs, seed) {
    const built = buildModel({ inputs, outputs, "losses": outputs.map(() => new gw.losses.MeanSquaredError()), "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
    const { graph, train } = built;
    const random = new Random(seed, "layers");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, { "backend": CPU.name, device });
    const sample = (shape) => shape.filter((dimension) => typeof dimension === "number");
    try {
        for (let step = 0; step < 12; step++) {
            const batch = step % 3 === 2 ? 3 : 5;
            const feeds = { [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" }) };
            if (graph.inputs.has(RANDOM_STEP)) {
                feeds[RANDOM_STEP] = new Tensor([step], [], { "dtype": "uint32" });
            }
            [...built.inputNames, ...built.targetNames].forEach((name) => {
                const shape = [batch, ...sample(graph.inputs.get(name).shape)];
                feeds[name] = new Tensor(Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => random.normal()), shape);
            });
            const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
            const actual = executable.run({ feeds, "variables": compiled });
            actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
            [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
        }
        for (const name of graph.variables.keys()) {
            assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
        }
        return graph;
    } finally {
        executable.dispose();
        built.release();
    }
}

test("sequences through TimeDistributed, PReLU, the normalizations, dropout and noise train exactly like the interpreter", () => {
    const input = new L.Input({ "shape": [4, 3] });
    let x = new L.TimeDistributed({ "layer": new L.Dense({ "units": 6 }) }).connect(input);
    x = new L.PReLU({ "sharedAxes": [1], "alphaInitializer": new gw.initializers.RandomUniform({ "min": 0, "max": 0.3 }) }).connect(x);
    x = new L.SpatialDropout1D({ "rate": 0.25 }).connect(x);
    x = new L.GroupNormalization({ "groups": 3 }).connect(x);
    x = new L.GaussianNoise({ "stddev": 0.1 }).connect(x);
    x = new L.Reshape({ "targetShape": [-1] }).connect(new L.Permute({ "dims": [2, 1] }).connect(x));
    x = new L.ReLU({ "maxValue": 2, "negativeSlope": 0.1, "threshold": 0.1 }).connect(new L.Dense({ "units": 8 }).connect(x));
    x = new L.RMSNormalization().connect(new L.GaussianDropout({ "rate": 0.2 }).connect(x));
    x = new L.AlphaDropout({ "rate": 0.1 }).connect(new L.Dense({ "units": 6, "activation": "selu" }).connect(x));
    const graph = trainsExactly([input], [new L.Softmax().connect(new L.Dense({ "units": 3 }).connect(x))], 21);
    assert.ok([...graph.variables.keys()].some((name) => /^timeDistributed_\d+\/dense_\d+\/kernel$/.test(name)));
});

test("merging two inputs, the activation layers and RepeatVector train exactly like the interpreter", () => {
    const left = new L.Input({ "shape": [5] });
    const right = new L.Input({ "shape": [5] });
    const a = new L.Dense({ "units": 5 }).connect(left);
    const b = new L.Dense({ "units": 5 }).connect(right);
    const merged = [
        new L.Subtract().connect(a, b), new L.Multiply().connect(a, b, a), new L.Average().connect(a, b),
        new L.Maximum().connect(a, b), new L.Minimum().connect(a, b, right),
        new L.Dot({ "axes": 1 }).connect(a, b), new L.Dot({ "axes": -1, "normalize": true }).connect(a, right)
    ];
    let x = new L.LeakyReLU().connect(new L.Concatenate().connect(...merged));
    x = new L.UnitNormalization().connect(new L.ELU({ "alpha": 0.5 }).connect(new L.Dense({ "units": 4 }).connect(x)));
    x = new L.Flatten().connect(new L.RepeatVector({ "n": 2 }).connect(x));
    // A product of matrices per sample: [2, 4] by [4, 3].
    const matrix = new L.Reshape({ "targetShape": [4, 3] }).connect(new L.Dense({ "units": 12 }).connect(right));
    const product = new L.Dot({ "axes": [2, 1] }).connect(new L.Reshape({ "targetShape": [2, 4] }).connect(x), matrix);
    trainsExactly([left, right], [new L.Activation({ "activation": "tanh" }).connect(new L.Flatten().connect(product))], 22);
});

test("TimeDistributed of a Conv2D over frames trains exactly like the interpreter", () => {
    const video = new L.Input({ "shape": [3, 5, 5, 2] });
    const frames = new L.TimeDistributed({ "layer": new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu" }) }).connect(video);
    const pooled = new L.TimeDistributed({ "layer": new L.GlobalAveragePooling2D() }).connect(new L.TimeDistributed({ "layer": new L.SpatialDropout2D({ "rate": 0.25 }) }).connect(frames));
    trainsExactly([video], [new L.TimeDistributed({ "layer": new L.Dense({ "units": 2 }) }).connect(pooled)], 23);
});

test("the convolution layers of one and two axes train exactly like the interpreter", () => {
    // Sequences: causal, depthwise, separable with strides, and back to their length transposed.
    const sequence = new L.Input({ "shape": [8, 3] });
    let x = new L.Conv1D({ "filters": 4, "kernelSize": 3, "padding": "causal", "dilationRate": 2, "activation": "relu" }).connect(sequence);
    x = new L.DepthwiseConv1D({ "kernelSize": 3, "padding": "same", "depthMultiplier": 2 }).connect(x);
    x = new L.SeparableConv1D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": "same", "activation": "relu" }).connect(x);
    const steps = new L.Conv1DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": "same" }).connect(x);
    // Images: depthwise with strides, separable, grouped, and the size again transposed.
    const image = new L.Input({ "shape": [6, 6, 4] });
    let y = new L.DepthwiseConv2D({ "kernelSize": 3, "strides": 2, "padding": "same", "depthMultiplier": 2, "activation": "relu" }).connect(image);
    y = new L.SeparableConv2D({ "filters": 4, "kernelSize": [3, 2], "padding": "same", "dilationRate": [2, 1] }).connect(y);
    y = new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "groups": 2, "activation": "relu" }).connect(y);
    const pixels = new L.Conv2DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": "same", "outputPadding": 1 }).connect(y);
    trainsExactly([sequence, image], [steps, pixels], 24);
});

test("the convolution layers of three axes train exactly like the interpreter", () => {
    // Volumes: strided, dilated and grouped, and back to their size transposed.
    const clip = new L.Input({ "shape": [5, 4, 4, 2] });
    let x = new L.Conv3D({ "filters": 4, "kernelSize": 3, "strides": [2, 1, 2], "padding": "same", "activation": "relu" }).connect(clip);
    x = new L.Conv3D({ "filters": 4, "kernelSize": [2, 2, 1], "padding": "same", "dilationRate": [2, 1, 1], "groups": 2 }).connect(x);
    const volume = new L.Conv3DTranspose({ "filters": 2, "kernelSize": [3, 2, 3], "strides": [2, 1, 2], "padding": "same" }).connect(x);
    trainsExactly([clip], [volume], 25);
});

test("the pooling layers in one to three dimensions train exactly like the interpreter", () => {
    const sequence = new L.Input({ "shape": [9, 3] });
    let x = new L.Conv1D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(sequence);
    x = new L.MaxPooling1D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(x);
    x = new L.AveragePooling1D({ "poolSize": 2, "strides": 1, "padding": "same" }).connect(x);
    const steps = new L.Dense({ "units": 2 }).connect(new L.GlobalMaxPooling1D().connect(x));
    const image = new L.Input({ "shape": [7, 6, 2] });
    let y = new L.Conv2D({ "filters": 3, "kernelSize": 3, "padding": "same" }).connect(image);
    y = new L.MaxPooling2D({ "poolSize": 3, "strides": [2, 1], "padding": "same" }).connect(y);
    y = new L.AveragePooling2D({ "poolSize": [2, 3], "strides": [1, 2] }).connect(y);
    const pixels = new L.Dense({ "units": 2 }).connect(new L.GlobalAveragePooling2D().connect(y));
    const clip = new L.Input({ "shape": [4, 5, 5, 1] });
    let z = new L.Conv3D({ "filters": 2, "kernelSize": 2, "padding": "same", "activation": "relu" }).connect(clip);
    z = new L.MaxPooling3D({ "poolSize": [2, 3, 3], "strides": 2, "padding": "same" }).connect(z);
    z = new L.AveragePooling3D({ "poolSize": 2, "strides": 1, "padding": "same" }).connect(z);
    const volume = new L.Flatten().connect(new L.GlobalMaxPooling3D({ "keepDims": true }).connect(z));
    trainsExactly([sequence, image, clip], [steps, pixels, volume], 26);
});

test("the recurrent layers, both ways, with masks and Bidirectional, train exactly like the interpreter", () => {
    const input = new L.Input({ "shape": [5, 3] });
    // A mask of numbers: the relu of normally distributed ones makes about half the steps padding.
    const steps = new L.Input({ "shape": [5] });
    const mask = new L.ReLU().connect(steps);
    let x = new L.Bidirectional({ "layer": new L.LSTM({ "units": 4, "returnSequences": true, "mask": true }) }).connect(input, mask);
    x = new L.GRU({ "units": 3, "returnSequences": true, "goBackwards": true }).connect(x);
    x = new L.GRU({ "units": 3, "resetAfter": false, "returnSequences": true, "mask": true }).connect(x, mask);
    const last = new L.SimpleRNN({ "units": 2, "activation": "relu", "returnState": true });
    last.connect(x);
    const graph = trainsExactly([input, steps], [new L.Dense({ "units": 2 }).connect(last.output(1))], 31);
    assert.ok(graph.variables.has(`${last.name}/recurrentKernel`));
});

test("Attention, AdditiveAttention and GroupQueryAttention, with masks and dropout, train exactly like the interpreter", () => {
    const query = new L.Input({ "shape": [4, 3] });
    const memory = new L.Input({ "shape": [6, 3] });
    // A mask of numbers: the relu of normally distributed ones hides about half the positions.
    const positions = new L.Input({ "shape": [6] });
    const mask = new L.ReLU().connect(positions);
    const parts = [
        new L.Attention({ "useScale": true, "causal": true, "dropout": 0.2 }).connect(query),
        new L.Attention({ "scoreMode": "concat", "useScale": true, "mask": true }).connect(query, memory, memory, mask),
        new L.AdditiveAttention({ "mask": true, "dropout": 0.3, "seed": 4 }).connect(query, memory, mask),
        new L.GroupQueryAttention({ "headDim": 2, "queryHeads": 4, "keyValueHeads": 2, "causal": true, "mask": true, "dropout": 0.1 }).connect(query, memory, mask),
        new L.GroupQueryAttention({ "headDim": 3, "queryHeads": 2, "keyValueHeads": 1 }).connect(query, memory)
    ];
    const graph = trainsExactly([query, memory, positions], [new L.Dense({ "units": 2 }).connect(new L.Concatenate().connect(...parts))], 37);
    assert.ok([...graph.variables.keys()].some((name) => name.endsWith("/concatScoreWeight")));
});
