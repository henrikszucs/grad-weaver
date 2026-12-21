// What the line demo (fit-line.js) calculates: the model of GradWeaver that learns the line, a step of
// its training, the loss of a line, and the best line there is, which least squares gives at once.

const mean = (points, of) => points.reduce((sum, [x, y]) => sum + of(x, y), 0) / points.length;

/** The mean squared error of the line y = w · x + b on the points. */
export const lossOf = (points, { w, b }) => mean(points, (x, y) => (w * x + b - y) ** 2);

/** The line with the smallest loss there is, or null where many are as good (all at one x). */
export function bestLine(points) {
    const [middleX, middleY] = [mean(points, (x) => x), mean(points, (_, y) => y)];
    const wide = mean(points, (x) => (x - middleX) ** 2);
    if (!(wide > 1e-9)) {
        return null;
    }
    const w = mean(points, (x, y) => (x - middleX) * (y - middleY)) / wide;
    return { w, "b": middleY - w * middleX };
}

/** The model: one number in, one out, and the learning rate that `rate()` gives at each step. */
export function lineModel(gw, resource, rate) {
    const input = new gw.layers.Input({ "shape": [1] });
    const output = new gw.layers.Dense({ "units": 1, "name": "line" }).connect(input);
    return gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.SGD({ "learningRate": () => rate() }),
        "resources": [resource]
    });
}

/** One step of gradient descent on all points; resolves to the line after it. */
export async function stepOf(gw, model, points) {
    const dataset = new gw.data.Dataset(async ([x, y]) => ({
        "x": new gw.data.Tensor(new Float32Array([x]), [1]),
        "y": new gw.data.Tensor(new Float32Array([y]), [1])
    }), { "batch": points.length });
    dataset.add(...points);
    await model.fit(dataset, { "epochs": 1 });
    const { "line/kernel": kernel, "line/bias": bias } = await model.getWeights();
    const line = { "w": (await kernel.data())[0], "b": (await bias.data())[0] };
    kernel.dispose();
    bias.dispose();
    return line;
}

/** Puts the model's line at { w, b }. */
export async function putLine(gw, model, { w, b }) {
    const values = {
        "line/kernel": new gw.data.Tensor(new Float32Array([w]), [1, 1]),
        "line/bias": new gw.data.Tensor(new Float32Array([b]), [1])
    };
    await model.setWeights(values);
    Object.values(values).forEach((tensor) => tensor.dispose());
}
