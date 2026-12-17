// The networks of large.mjs, by name: for each, `create(resource, compile)`, which resolves to its
// model (`compile`: its compile options, if any; large-profile.mjs gives a precision);
// `sample()`, one made-up sample { x, y } as a dataset's loader returns it; and the batch a
// step takes on a GPU (`batch`) and on a CPU (`cpuBatch`).

import gw from "../../../src/index.js";

const L = gw.layers;

// A convolution without a bias, batch normalization, and relu where `activation` says.
function convolution(x, filters, kernelSize, strides, activation = true) {
    const convolved = new L.Conv2D({ filters, kernelSize, strides, "padding": "same", "useBias": false }).connect(x);
    const normalized = new L.BatchNormalization().connect(convolved);
    return activation ? new L.ReLU().connect(normalized) : normalized;
}

// ResNet's bottleneck block: 1 x 1 to `filters`, 3 x 3 (with the stride, as torchvision's
// ResNet-50 has it), 1 x 1 to four times as many, added to the input, which a 1 x 1
// convolution fits where its shape differs.
function bottleneck(x, filters, strides, project) {
    let y = convolution(x, filters, 1, 1);
    y = convolution(y, filters, 3, strides);
    y = convolution(y, 4 * filters, 1, 1, false);
    const shortcut = project ? convolution(x, 4 * filters, 1, strides, false) : x;
    return new L.ReLU().connect(new L.Add().connect(shortcut, y));
}

// ResNet-50 (He et al., 2015) for images of 224 x 224 and 1000 classes: 25.6 million parameters.
function resnet50(resource, compile = undefined) {
    const input = new L.Input({ "shape": [224, 224, 3] });
    let x = convolution(input, 64, 7, 2);
    x = new L.MaxPooling2D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(x);
    [[64, 3], [128, 4], [256, 6], [512, 3]].forEach(([filters, blocks], stage) => {
        for (let block = 0; block < blocks; block++) {
            x = bottleneck(x, filters, block === 0 && stage > 0 ? 2 : 1, block === 0);
        }
    });
    const scores = new L.Dense({ "units": 1000 }).connect(new L.GlobalAveragePooling2D().connect(x));
    return gw.model.create({
        "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01, "momentum": 0.9 }), "resources": [resource], ...(compile ? { compile } : {})
    });
}

// GPT-2 small (Radford et al., 2019) for 1024 tokens: 12 blocks of width 768 with 12 heads, the
// scores from the table of the 50,257 tokens (tied): 124.4 million parameters. No dropout.
function gpt2(resource, compile = undefined) {
    const [context, width, heads, vocabulary] = [1024, 768, 12, 50257];
    const normalized = (x) => new L.LayerNormalization({ "epsilon": 1e-5 }).connect(x);
    const input = new L.Input({ "shape": [context], "dtype": "int32" });
    const tokens = new L.Embedding({ "inputDim": vocabulary, "outputDim": width });
    let x = new L.PositionEmbedding().connect(tokens.connect(input));
    for (let block = 0; block < 12; block++) {
        const attended = new L.MultiHeadAttention({ heads, "keyDim": width / heads, "causal": true }).connect(normalized(x));
        x = new L.Add().connect(x, attended);
        const hidden = new L.Dense({ "units": 4 * width, "activation": "gelu" }).connect(normalized(x));
        x = new L.Add().connect(x, new L.Dense({ "units": width }).connect(hidden));
    }
    const scores = new L.Dense({ "units": vocabulary, "tiedTo": tokens, "useBias": false }).connect(normalized(x));
    return gw.model.create({
        "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.0001 }), "resources": [resource], ...(compile ? { compile } : {})
    });
}

// Made-up tokens: 1024 of them, and the same moved on by one as the targets.
function tokens() {
    const made = Int32Array.from({ "length": 1025 }, (_, index) => (index * 7919 + 13) % 50257);
    return { "x": new gw.data.Tensor(made.slice(0, 1024), [1024], { "dtype": "int32" }), "y": new gw.data.Tensor(made.slice(1), [1024], { "dtype": "int32" }) };
}

export const NETWORKS = {
    "resnet50": {
        "create": resnet50,
        "sample": () => ({ "x": new gw.data.Tensor(new Float32Array(224 * 224 * 3).fill(0.5), [224, 224, 3]), "y": new gw.data.Tensor([7], [], { "dtype": "int32" }) }),
        "batch": 16,
        "cpuBatch": 2
    },
    "gpt2": { "create": gpt2, "sample": tokens, "batch": 4, "cpuBatch": 1 }
};
