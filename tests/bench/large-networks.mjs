// The networks of large.mjs, by name: for each, `create(resource)`, which resolves to its model;
// `sample()`, one made-up sample { x, y } as a dataset's loader returns it; and the batch a
// step takes on a GPU (`batch`) and on a CPU (`cpuBatch`).

import gw from "../../src/index.js";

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
function resnet50(resource) {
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
        "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01, "momentum": 0.9 }), "resources": [resource]
    });
}

export const NETWORKS = {
    "resnet50": {
        "create": resnet50,
        "sample": () => ({ "x": new gw.data.Tensor(new Float32Array(224 * 224 * 3).fill(0.5), [224, 224, 3]), "y": new gw.data.Tensor([7], [], { "dtype": "int32" }) }),
        "batch": 16,
        "cpuBatch": 2
    }
};
