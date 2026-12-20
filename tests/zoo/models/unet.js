// The zoo's U-Net (python/segmentation.py: Ronneberger et al., 2015, its convolutions padded and
// batch-normalized, as commonly trained today), ported to GradWeaver's layers as a user porting
// it would, each named as the PyTorch module, so that importWeights() with { layout: "pytorch" }
// finds every weight: a double convolution (3 x 3, batch normalization, ReLU, twice) at each of
// five widths, a 2 x 2 max pooling down between them; back up, a transposed 2 x 2 convolution of
// stride 2, its result joined after the skip of the same width and convolved twice; a 1 x 1
// convolution to the classes' scores. Channels last. Two outputs: the scores, and their softmax,
// which the Dice loss takes.

import { activate, conv, norm } from "./torch-blocks.js";

// The double convolution "<name>.0" to "<name>.5" (conv, norm, ReLU, conv, norm, ReLU) to `filters`.
function doubleConv(gw, x, channels, filters, name) {
    const first = activate(gw, norm(gw, conv(gw, x, { channels, filters, "kernel": 3, "padding": 1, "name": `${name}.0` }), `${name}.1`), "relu");
    return activate(gw, norm(gw, conv(gw, first, { "channels": filters, filters, "kernel": 3, "padding": 1, "name": `${name}.3` }), `${name}.4`), "relu");
}

/**
 * The layers of a U-Net of `classes` on images of `size` ([height, width], multiples of 16) whose
 * Input is of `dtype`, its widths `widths`. Gives { input, outputs: [scores, probabilities] },
 * each [batch, height, width, classes].
 */
export function unet(gw, { classes, size, widths = [32, 64, 128, 256, 512], dtype = "float32" }) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [...size, 3], dtype, "name": "images" });
    const skips = [doubleConv(gw, input, 3, widths[0], "inc")];
    widths.slice(1).forEach((width, index) => {
        const pooled = new L.MaxPooling2D({ "poolSize": 2 }).connect(skips.at(-1));
        skips.push(doubleConv(gw, pooled, widths[index], width, `downs.${index}.1`));
    });
    let x = skips.pop();
    widths.slice(0, -1).reverse().forEach((width, index) => {
        const up = new L.Conv2DTranspose({ "filters": width, "kernelSize": 2, "strides": 2, "padding": "valid", "useBias": true, "name": `ups.${index}` }).connect(x);
        x = doubleConv(gw, new L.Concatenate({ "axis": -1 }).connect(skips.pop(), up), 2 * width, width, `convs.${index}`);
    });
    const scores = new L.Conv2D({ "filters": classes, "kernelSize": 1, "useBias": true, "name": "outc" }).connect(x);
    const probabilities = new L.Activation({ "activation": "softmax" }).connect(scores);
    return { input, "outputs": [scores, probabilities] };
}
