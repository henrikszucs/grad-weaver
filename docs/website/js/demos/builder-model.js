// The network of the builder (builder.js): the model of GradWeaver made from the reader's
// choices, its training, and its weights read back. What each neuron answers, which the page draws
// after every epoch, is calculated here from those weights: the same sums and activations as the
// model's own (tests/website/website-demos-live.test.js compares them with predict()).

/** The activations offered: what each does to a neuron's sum. */
export const ACTIVATIONS = {
    "tanh": { "title": "Tanh", "of": Math.tanh, "bounded": true },
    "relu": { "title": "ReLU", "of": (x) => Math.max(x, 0), "bounded": false },
    "sigmoid": { "title": "Sigmoid", "of": (x) => 1 / (1 + Math.exp(-x)), "bounded": true },
    "linear": { "title": "None (straight lines only)", "of": (x) => x, "bounded": false }
};

export const OPTIMIZERS = {
    "sgd": { "title": "SGD: plain steps", "make": (gw, learningRate) => new gw.optimizers.SGD({ learningRate }) },
    "momentum": { "title": "SGD with momentum", "make": (gw, learningRate) => new gw.optimizers.SGD({ learningRate, "momentum": 0.9 }) },
    "adam": { "title": "Adam", "make": (gw, learningRate) => new gw.optimizers.Adam({ learningRate }) }
};

export const REGULARIZERS = {
    "none": { "title": "None", "make": () => null },
    "l1": { "title": "L1: a few weights only", "make": (gw) => new gw.regularizers.L1({ "l1": 0.003 }) },
    "l2": { "title": "L2: small weights", "make": (gw) => new gw.regularizers.L2({ "l2": 0.003 }) }
};

/**
 * Makes the model: `inputs` numbers in, a Dense layer for each of `layers` (its number of
 * neurons), and one number out. For a problem of two colours that is a score, whose sigmoid is the
 * chance of blue; for one of numbers, the number itself. `rate()` gives the learning rate at
 * each step, and `seed` the starting weights.
 */
export function createNetwork(gw, resource, { inputs, layers, activation, optimizer, regularizer, kind, seed, rate }) {
    const dense = (units, name, own = {}) => {
        const term = REGULARIZERS[regularizer].make(gw);
        const start = activation === "relu" ? new gw.initializers.HeNormal({ seed }) : new gw.initializers.GlorotUniform({ seed });
        return new gw.layers.Dense({ units, name, "kernelInitializer": start, ...(term === null ? {} : { "kernelRegularizer": term }), ...own });
    };
    const input = new gw.layers.Input({ "shape": [inputs] });
    const hidden = layers.reduce((below, units, index) => dense(units, `layer${index}`, activation === "linear" ? {} : { activation }).connect(below), input);
    return gw.model.create({
        "inputs": [input],
        "outputs": [dense(1, `layer${layers.length}`).connect(hidden)],
        "losses": [kind === "colors" ? new gw.losses.BinaryCrossEntropy() : new gw.losses.MeanSquaredError()],
        "optimizer": OPTIMIZERS[optimizer].make(gw, () => rate()),
        "resources": [resource]
    });
}

/** The dataset of points for a network that gets `columns` (a column of numbers per input). */
export function datasetOf(gw, points, columns, kind, batch) {
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(Float32Array.from(columns, (column) => column[index]), [columns.length]),
        "y": new gw.data.Tensor(new Float32Array([kind === "colors" ? (points[index].value + 1) / 2 : points[index].value]), [1])
    }), { batch, "shuffle": true, "seed": 1 });
    dataset.add(...points.keys());
    return dataset;
}

/**
 * The model's weights as plain numbers, a layer after the other: { kernel, bias, units }, where
 * kernel[i * units + j] joins input i to neuron j.
 */
export async function weightsOf(model, count) {
    const tensors = await model.getWeights();
    const layers = [];
    for (let index = 0; index < count; index++) {
        const [kernel, bias] = [tensors[`layer${index}/kernel`], tensors[`layer${index}/bias`]];
        layers.push({ "kernel": Float32Array.from(await kernel.data()), "bias": Float32Array.from(await bias.data()), "units": bias.shape[0] });
    }
    Object.values(tensors).forEach((tensor) => tensor.dispose());
    return layers;
}

/** Gives a model of the same layers the weights that weightsOf() read. */
export async function putWeights(gw, model, layers) {
    const values = Object.fromEntries(layers.flatMap(({ kernel, bias, units }, index) => [
        [`layer${index}/kernel`, new gw.data.Tensor(kernel, [kernel.length / units, units])],
        [`layer${index}/bias`, new gw.data.Tensor(bias, [units])]
    ]));
    await model.setWeights(values);
    Object.values(values).forEach((tensor) => tensor.dispose());
}

/**
 * What every neuron answers for each row of `columns`: a column per neuron, layer after layer,
 * the last layer's one column the network's score or number.
 */
export function answersOf(layers, activation, columns) {
    const rows = columns[0].length;
    const { of } = ACTIVATIONS[activation];
    let below = columns;
    return layers.map(({ kernel, bias, units }, index) => {
        const last = index === layers.length - 1;
        below = Array.from({ "length": units }, (_, unit) => {
            const sums = new Float64Array(rows).fill(bias[unit]);
            below.forEach((column, i) => {
                const weight = kernel[i * units + unit];
                for (let row = 0; row < rows; row++) {
                    sums[row] += weight * column[row];
                }
            });
            return last ? sums : sums.map(of);
        });
        return below;
    });
}

/** A network's answer as a value from -1 (orange) to 1 (blue): of a score, twice its chance less 1. */
export const valueOf = (answer, kind) => kind === "colors" ? Math.tanh(answer / 2) : answer;

/**
 * How wrong the answers are for the points, as the model's own loss has it, and the share of
 * points on the right side (null for a problem of numbers).
 */
export function measured(answers, points, kind) {
    let loss = 0;
    let right = 0;
    points.forEach(({ value }, index) => {
        const answer = answers[index];
        if (kind === "colors") {
            loss += Math.max(answer, 0) - answer * (value + 1) / 2 + Math.log1p(Math.exp(-Math.abs(answer)));
            right += answer > 0 === value > 0 ? 1 : 0;
        } else {
            loss += (answer - value) ** 2;
        }
    });
    return points.length === 0 ? { "loss": NaN, "right": null } : { "loss": loss / points.length, "right": kind === "colors" ? right / points.length : null };
}
