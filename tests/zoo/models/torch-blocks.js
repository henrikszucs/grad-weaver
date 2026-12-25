// PyTorch's building blocks as the zoo's ports write them (the plan's decision 2), each layer named
// as PyTorch's module, so that importWeights() with { layout: "pytorch" } finds its weights:
// torch.nn.Conv2d with PyTorch's padding (a number of zeros on each side, the layer's own);
// BatchNorm2d with its epsilon and momentum (ours is 1 minus PyTorch's) and its running variance
// (unbiased); and torchvision's Conv2dNormActivation and SqueezeExcitation (torchvision.ops.misc).
// Channels last.

/**
 * torch.nn.Conv2d of a square `kernel` on `channels` channels: `padding` zeros on each side,
 * `groups` (a depthwise convolution where it is the channels and the filters), with or without a
 * bias.
 */
export function conv(gw, x, { channels, filters, kernel, stride = 1, padding = 0, groups = 1, bias = false, name }) {
    const L = gw.layers;
    const common = { "kernelSize": kernel, "strides": stride, padding, "useBias": bias, name };
    if (groups > 1 && groups === channels && filters === channels) {
        return new L.DepthwiseConv2D(common).connect(x);
    }
    return new L.Conv2D({ filters, groups, ...common }).connect(x);
}

/**
 * torch.nn.BatchNorm2d with PyTorch's `eps` and `momentum` (default 1e-5 and 0.1), its running
 * variance the batch's unbiased one, as PyTorch's `running_var`.
 */
export const norm = (gw, x, name, { eps = 1e-5, momentum = 0.1 } = {}) => new gw.layers.BatchNormalization({ "epsilon": eps, "momentum": 1 - momentum, "movingVariance": "unbiased", name }).connect(x);

/** An activation by its name in gw.activations ("relu", "hardSilu", "silu", ...), or none. */
export const activate = (gw, x, activation) => (activation === null ? x : new gw.layers.Activation({ activation }).connect(x));

/**
 * torchvision's Conv2dNormActivation: a convolution without a bias ("<name>.0"), its batch
 * normalization ("<name>.1") and `activation`, the padding half the kernel. `norms` are the
 * normalization's settings (norm()).
 */
export function convNormActivation(gw, x, { channels, filters, kernel, stride = 1, groups = 1, activation = "relu", norms, name }) {
    const y = conv(gw, x, { channels, filters, kernel, stride, "padding": (kernel - 1) / 2, groups, "name": `${name}.0` });
    return activate(gw, norm(gw, y, `${name}.1`, norms), activation);
}

/**
 * torchvision's SqueezeExcitation on `channels` channels: their mean over the image, through
 * "<name>.fc1" (1 x 1, `squeeze` channels, a bias), `activation`, "<name>.fc2" (back to
 * `channels`) and `scale` (an activation), times the input.
 */
export function squeezeExcitation(gw, x, { channels, squeeze, activation = "relu", scale = "sigmoid", name }) {
    const L = gw.layers;
    const mean = new L.GlobalAveragePooling2D({ "keepDims": true }).connect(x);
    const reduced = activate(gw, conv(gw, mean, { channels, "filters": squeeze, "kernel": 1, "bias": true, "name": `${name}.fc1` }), activation);
    const weights = activate(gw, conv(gw, reduced, { "channels": squeeze, "filters": channels, "kernel": 1, "bias": true, "name": `${name}.fc2` }), scale);
    return new L.Multiply().connect(x, weights);
}

/** torchvision's _make_divisible: `value` to a multiple of `divisor`, not below 90% of it. */
export function makeDivisible(value, divisor = 8) {
    const made = Math.max(divisor, Math.floor((value + divisor / 2) / divisor) * divisor);
    return made < 0.9 * value ? made + divisor : made;
}
