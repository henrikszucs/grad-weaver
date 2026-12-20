// MobileNetV3-Small as torchvision builds it (torchvision.models.mobilenetv3; Howard et al., 2019),
// ported with PyTorch's blocks (torch-blocks.js), each layer named as torchvision's module:
// inverted residual blocks of an expanding 1 x 1 convolution, a depthwise one, squeeze-and-
// excitation (scaled by a hard sigmoid) and a projecting 1 x 1 convolution, with ReLU or
// hard-swish ("hardSilu"); batch normalization with torchvision's epsilon of 0.001 and momentum of
// 0.01. Images are channels last.

import { convNormActivation, makeDivisible, squeezeExcitation } from "./torch-blocks.js";

const NORMS = { "eps": 0.001, "momentum": 0.01 };

// MobileNetV3-Small's blocks, torchvision's table: [kernel, expanded, out, squeeze-and-excitation,
// activation, stride], from 16 channels.
const SMALL = [
    [3, 16, 16, true, "relu", 2],
    [3, 72, 24, false, "relu", 2],
    [3, 88, 24, false, "relu", 1],
    [5, 96, 40, true, "hardSilu", 2],
    [5, 240, 40, true, "hardSilu", 1],
    [5, 240, 40, true, "hardSilu", 1],
    [5, 120, 48, true, "hardSilu", 1],
    [5, 144, 48, true, "hardSilu", 1],
    [5, 288, 96, true, "hardSilu", 2],
    [5, 576, 96, true, "hardSilu", 1],
    [5, 576, 96, true, "hardSilu", 1]
];

// torchvision's InvertedResidual ("<name>.block.<k>"), with its residual sum where the stride is 1
// and the channels stay.
function invertedResidual(gw, x, { channels, kernel, expanded, out, se, activation, stride, name }) {
    const parts = [];
    let y = x;
    const next = () => `${name}.block.${parts.push(0) - 1}`;
    if (expanded !== channels) {
        y = convNormActivation(gw, y, { channels, "filters": expanded, "kernel": 1, activation, "norms": NORMS, "name": next() });
    }
    y = convNormActivation(gw, y, { "channels": expanded, "filters": expanded, kernel, stride, "groups": expanded, activation, "norms": NORMS, "name": next() });
    if (se) {
        y = squeezeExcitation(gw, y, { "channels": expanded, "squeeze": makeDivisible(Math.floor(expanded / 4)), "activation": "relu", "scale": "hardSigmoid", "name": next() });
    }
    y = convNormActivation(gw, y, { "channels": expanded, "filters": out, "kernel": 1, "activation": null, "norms": NORMS, "name": next() });
    return stride === 1 && channels === out ? new gw.layers.Add().connect(y, x) : y;
}

/**
 * The layers of MobileNetV3-Small on images of `size` (3 channels) of `dtype`, with `classes`
 * scores, and `dropout` before the last layer as torchvision's (0.2; the zoo's comparisons take
 * 0). Gives { input, output }.
 */
export function mobilenetV3Small(gw, { classes = 1000, size = [224, 224], dtype = "float32", dropout = 0.2 } = {}) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [...size, 3], dtype });
    let x = convNormActivation(gw, input, { "channels": 3, "filters": 16, "kernel": 3, "stride": 2, "activation": "hardSilu", "norms": NORMS, "name": "features.0" });
    let channels = 16;
    SMALL.forEach(([kernel, expanded, out, se, activation, stride], index) => {
        x = invertedResidual(gw, x, { channels, kernel, expanded, out, se, activation, stride, "name": `features.${index + 1}` });
        channels = out;
    });
    x = convNormActivation(gw, x, { channels, "filters": 6 * channels, "kernel": 1, "activation": "hardSilu", "norms": NORMS, "name": `features.${SMALL.length + 1}` });
    x = new L.GlobalAveragePooling2D().connect(x);
    x = new L.Activation({ "activation": "hardSilu" }).connect(new L.Dense({ "units": 1024, "name": "classifier.0" }).connect(x));
    if (dropout > 0) {
        x = new L.Dropout({ "rate": dropout }).connect(x);
    }
    const output = new L.Dense({ "units": classes, "name": "classifier.3" }).connect(x);
    return { input, output };
}
