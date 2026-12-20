// ResNet of basic blocks (ResNet-18 and 34) as torchvision builds it (torchvision.models.resnet; He
// et al., 2016), ported to GradWeaver's layers as a user porting it would: each layer named as
// torchvision's module, so that importWeights() with { layout: "pytorch" } finds every weight;
// batch normalization with PyTorch's epsilon and momentum (ours is 1 minus PyTorch's); PyTorch's
// padding, the same on both sides, where TensorFlow's "same" would differ (a strided convolution,
// the max pool). Images are channels last.

// A convolution of a `kernel` square, `padding` zeros on every side, without a bias, as
// torchvision's are: "same" where TensorFlow's pads the same (a stride of 1, half the kernel on
// each side), else the zeros added first (TensorFlow's "same" pads more after than before).
function conv(gw, x, { filters, kernel, stride = 1, padding = 0, name }) {
    const L = gw.layers;
    const same = stride === 1 && padding === (kernel - 1) / 2;
    const padded = !same && padding > 0 ? new L.ZeroPadding2D({ padding }).connect(x) : x;
    return new L.Conv2D({ filters, "kernelSize": kernel, "strides": stride, "padding": same ? "same" : "valid", "useBias": false, name }).connect(padded);
}

// torchvision's BatchNorm2d: epsilon 1e-5, momentum 0.1 (ours: 0.9).
const norm = (gw, x, name) => new gw.layers.BatchNormalization({ "epsilon": 1e-5, "momentum": 0.9, name }).connect(x);

// torchvision's BasicBlock: two 3 x 3 convolutions, the first with the stride, and a residual sum,
// through a 1 x 1 convolution where the stride or the channels change (`downsample`).
function basicBlock(gw, x, { filters, stride, downsample, name }) {
    const L = gw.layers;
    let y = conv(gw, x, { filters, "kernel": 3, stride, "padding": 1, "name": `${name}.conv1` });
    y = new L.ReLU().connect(norm(gw, y, `${name}.bn1`));
    y = norm(gw, conv(gw, y, { filters, "kernel": 3, "padding": 1, "name": `${name}.conv2` }), `${name}.bn2`);
    const shortcut = downsample
        ? norm(gw, conv(gw, x, { filters, "kernel": 1, stride, "name": `${name}.downsample.0` }), `${name}.downsample.1`)
        : x;
    return new L.ReLU().connect(new L.Add().connect(y, shortcut));
}

/**
 * The layers of a ResNet of basic blocks on images of `size` (height and width, 3 channels) of
 * `dtype`: `blocks` per stage ([2, 2, 2, 2] is ResNet-18, [3, 4, 6, 3] ResNet-34), `classes`
 * scores. Gives { input, output }.
 */
export function resnet(gw, { blocks = [2, 2, 2, 2], classes = 1000, size = [224, 224], dtype = "float32" } = {}) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [...size, 3], dtype });
    let x = new L.ReLU().connect(norm(gw, conv(gw, input, { "filters": 64, "kernel": 7, "stride": 2, "padding": 3, "name": "conv1" }), "bn1"));
    // PyTorch pads a max pool with -inf; after a ReLU, zeros are the same.
    x = new L.MaxPooling2D({ "poolSize": 3, "strides": 2 }).connect(new L.ZeroPadding2D({ "padding": 1 }).connect(x));
    let channels = 64;
    blocks.forEach((count, stage) => {
        const filters = 64 * 2 ** stage;
        for (let block = 0; block < count; block++) {
            const stride = stage > 0 && block === 0 ? 2 : 1;
            x = basicBlock(gw, x, { filters, stride, "downsample": stride !== 1 || channels !== filters, "name": `layer${stage + 1}.${block}` });
            channels = filters;
        }
    });
    const output = new L.Dense({ "units": classes, "name": "fc" }).connect(new L.GlobalAveragePooling2D().connect(x));
    return { input, output };
}
