// The zoo's models of sequences (python/sequences.py), ported to GradWeaver's layers as a user
// porting them would, each named as the PyTorch module, so that importWeights() with
// { layout: "pytorch" } finds every weight: a recurrent layer (LSTM with PyTorch's two biases, or
// GRU with the reset after the state's product, as PyTorch's) and a Dense layer of its last step's
// output; and a temporal convolutional network, levels of two dilated causal convolutions with
// ReLU and a residual sum (a 1 x 1 convolution where the channels change), then ReLU, and a Dense
// layer of the last step. Series [batch, steps, features], one value forecast.

/**
 * A recurrent layer ("rnn", of `kind` "LSTM" or "GRU") of `units` over series of `steps` and
 * `features` (an Input of `dtype`), and its last output through "head". Gives { input, output }.
 */
export function recurrent(gw, { kind, steps, features, units, dtype = "float32" }) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [steps, features], dtype, "name": "series" });
    const layer = kind === "LSTM" ? new L.LSTM({ units, "recurrentBias": true, "name": "rnn" }) : new L.GRU({ units, "resetAfter": true, "name": "rnn" });
    return { input, "output": new L.Dense({ "units": 1, "name": "head" }).connect(layer.connect(input)) };
}

/**
 * A temporal convolutional network (Bai et al., 2018) of `levels` of `filters`, kernels of
 * `kernel` steps, dilated 2^level, over series of `steps` and `features`. Gives { input, output }.
 */
export function tcn(gw, { steps, features, filters, levels, kernel, dtype = "float32" }) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [steps, features], dtype, "name": "series" });
    let x = input;
    for (let level = 0; level < levels; level++) {
        const name = `blocks.${level}`;
        const conv = (part, value) => new L.Conv1D({ filters, "kernelSize": kernel, "dilationRate": 2 ** level, "padding": "causal", "activation": "relu", "name": `${name}.${part}` }).connect(value);
        const y = conv("conv2", conv("conv1", x));
        const skip = level === 0 && features !== filters ? new L.Conv1D({ filters, "kernelSize": 1, "name": `${name}.downsample` }).connect(x) : x;
        x = new L.Activation({ "activation": "relu" }).connect(new L.Add().connect(y, skip));
    }
    const last = new L.Flatten().connect(new L.Cropping1D({ "cropping": [steps - 1, 0] }).connect(x));
    return { input, "output": new L.Dense({ "units": 1, "name": "head" }).connect(last) };
}
