// EfficientNet-B0 as torchvision builds it (torchvision.models.efficientnet; Tan and Le, 2019),
// ported with PyTorch's blocks (torch-blocks.js), each layer named as torchvision's module: stages
// of MBConv blocks (an expanding 1 x 1 convolution, a depthwise one, squeeze-and-excitation scaled
// by a sigmoid, a projecting 1 x 1 convolution), SiLU, batch normalization with PyTorch's defaults.
// Stochastic depth on each residual block's branch, as torchvision's (StochasticDepth, "row"; the
// zoo compares with it at 0). Images are channels last.

import { convNormActivation, squeezeExcitation } from "./torch-blocks.js";

// EfficientNet-B0's stages, torchvision's table: [expand ratio, kernel, stride, in, out, blocks].
const B0 = [
    [1, 3, 1, 32, 16, 1],
    [6, 3, 2, 16, 24, 2],
    [6, 5, 2, 24, 40, 2],
    [6, 3, 2, 40, 80, 3],
    [6, 5, 1, 80, 112, 3],
    [6, 5, 2, 112, 192, 4],
    [6, 3, 1, 192, 320, 1]
];

// torchvision's MBConv ("<name>.block.<k>"), with its residual sum where the stride is 1 and the
// channels stay, the branch through stochastic depth of `rate`. Its squeeze-and-excitation
// squeezes to a quarter of the block's input channels.
function mbConv(gw, x, { channels, out, ratio, kernel, stride, rate, name }) {
    const expanded = channels * ratio;
    const parts = [];
    const next = () => `${name}.block.${parts.push(0) - 1}`;
    let y = x;
    if (expanded !== channels) {
        y = convNormActivation(gw, y, { channels, "filters": expanded, "kernel": 1, "activation": "silu", "name": next() });
    }
    y = convNormActivation(gw, y, { "channels": expanded, "filters": expanded, kernel, stride, "groups": expanded, "activation": "silu", "name": next() });
    y = squeezeExcitation(gw, y, { "channels": expanded, "squeeze": Math.max(1, Math.floor(channels / 4)), "activation": "silu", "scale": "sigmoid", "name": next() });
    y = convNormActivation(gw, y, { "channels": expanded, "filters": out, "kernel": 1, "activation": null, "name": next() });
    if (stride !== 1 || channels !== out) {
        return y;
    }
    return new gw.layers.Add().connect(new gw.layers.StochasticDepth({ rate, "mode": "row", "name": `${name}.stochastic_depth` }).connect(y), x);
}

/**
 * The layers of EfficientNet-B0 on images of `size` (3 channels) of `dtype`, with `classes`
 * scores, and `dropout` before the last layer as torchvision's (0.2; the zoo's comparisons take
 * 0); `stochasticDepth` torchvision's `stochastic_depth_prob` (its 0.2; 0 by default, as the zoo
 * compares), each block's rate in proportion to its place. Gives { input, output }.
 */
export function efficientnetB0(gw, { classes = 1000, size = [224, 224], dtype = "float32", dropout = 0.2, stochasticDepth = 0 } = {}) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [...size, 3], dtype });
    let x = convNormActivation(gw, input, { "channels": 3, "filters": 32, "kernel": 3, "stride": 2, "activation": "silu", "name": "features.0" });
    const total = B0.reduce((sum, stage) => sum + stage[5], 0);
    let place = 0;
    B0.forEach(([ratio, kernel, stride, first, out, blocks], stage) => {
        for (let block = 0; block < blocks; block++) {
            const channels = block === 0 ? first : out;
            const rate = (stochasticDepth * place++) / total;
            x = mbConv(gw, x, { channels, out, ratio, kernel, "stride": block === 0 ? stride : 1, rate, "name": `features.${stage + 1}.${block}` });
        }
    });
    x = convNormActivation(gw, x, { "channels": 320, "filters": 1280, "kernel": 1, "activation": "silu", "name": `features.${B0.length + 1}` });
    x = new L.GlobalAveragePooling2D().connect(x);
    if (dropout > 0) {
        x = new L.Dropout({ "rate": dropout }).connect(x);
    }
    const output = new L.Dense({ "units": classes, "name": "classifier.1" }).connect(x);
    return { input, output };
}
