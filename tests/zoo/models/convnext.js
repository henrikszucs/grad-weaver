// ConvNeXt (Liu et al., 2022) as torchvision builds it (convnext_tiny), ported to GradWeaver's
// layers as a user porting it would, each named as torchvision's module, so that importWeights()
// with { layout: "pytorch" } finds its weights (the layer scales too, a parameter of each block at
// its own key, which LayerScale reads): a stem of a 4 x 4 convolution of stride 4 and a layer
// normalization; four stages of blocks (a 7 x 7 depthwise convolution, a layer normalization, a
// Dense layer four times as wide with exact GELU and one back, times the layer scale, through
// stochastic depth, and added to the block's input), a layer normalization and a 2 x 2 convolution
// of stride 2 before each stage after the first; the mean over the image, a layer normalization
// and the classifier. Channels last, so torchvision's permutes around the Linear layers are not
// needed, and LayerNorm2d is a LayerNormalization of the last axis.

// ConvNeXt-Tiny's stages: channels and blocks.
const TINY = [[96, 3], [192, 3], [384, 9], [768, 3]];

/**
 * The layers of a ConvNeXt-Tiny of `classes` scores on images of `size` ([height, width],
 * multiples of 32) whose Input is of `dtype`; `stochasticDepth` the rate of the last block,
 * torchvision's `stochastic_depth_prob` (its 0.1; 0 by default, as the zoo compares), each block's
 * in proportion to its place. Gives { input, output }.
 */
export function convnextTiny(gw, { classes, size, dtype = "float32", stochasticDepth = 0 }) {
    const L = gw.layers;
    const total = TINY.reduce((sum, [, blocks]) => sum + blocks, 0);
    let place = 0;
    const normalized = (name, x) => new L.LayerNormalization({ "epsilon": 1e-6, name }).connect(x);
    const input = new L.Input({ "shape": [...size, 3], dtype, "name": "images" });
    let x = new L.Conv2D({ "filters": TINY[0][0], "kernelSize": 4, "strides": 4, "padding": "valid", "useBias": true, "name": "features.0.0" }).connect(input);
    x = normalized("features.0.1", x);
    TINY.forEach(([channels, blocks], stage) => {
        const at = 1 + 2 * stage;
        if (stage > 0) {
            const down = new L.Conv2D({ "filters": channels, "kernelSize": 2, "strides": 2, "padding": "valid", "useBias": true, "name": `features.${at - 1}.1` });
            x = down.connect(normalized(`features.${at - 1}.0`, x));
        }
        for (let block = 0; block < blocks; block++) {
            const name = `features.${at}.${block}`;
            let y = new L.DepthwiseConv2D({ "kernelSize": 7, "padding": "same", "useBias": true, "name": `${name}.block.0` }).connect(x);
            y = new L.Dense({ "units": 4 * channels, "activation": "geluExact", "name": `${name}.block.3` }).connect(normalized(`${name}.block.2`, y));
            y = new L.Dense({ "units": channels, "name": `${name}.block.5` }).connect(y);
            y = new L.LayerScale({ "initialValue": 1e-6, "name": `${name}.layer_scale` }).connect(y);
            const rate = (stochasticDepth * place++) / (total - 1);
            x = new L.Add().connect(x, new L.StochasticDepth({ rate, "mode": "row", "name": `${name}.stochastic_depth` }).connect(y));
        }
    });
    const pooled = normalized("classifier.0", new L.GlobalAveragePooling2D().connect(x));
    const output = new L.Dense({ "units": classes, "name": "classifier.2" }).connect(pooled);
    return { input, output };
}
