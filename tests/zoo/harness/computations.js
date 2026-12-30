// What a run of the zoo (runs.js) takes through a Computation: the gradient of an image model's
// scores with respect to its images, through ops.predict() (docs/plans/done/2026-12-30-models-in-computations.md),
// and a training step through a loop of one's own, ops.update() of the model's own optimizer on
// fit()'s objective (docs/plans/done/2026-12-30-training-loops-over-models.md).

import gw from "../../../src/index.js";

const DTYPES = new Map([[Float32Array, "float32"], [Float64Array, "float64"], [Int32Array, "int32"]]);

// A tensor of an array, { values, shape }.
const tensorOf = ({ values, shape }) => new gw.data.Tensor(values, shape, { "dtype": DTYPES.get(values.constructor) });

/**
 * The gradient, in inference mode, of the sum of each image's score of class `sample % classes`
 * with respect to `images` (an array), in float64.
 */
export async function gradientOf(model, images, classes) {
    const x = tensorOf(images);
    const [batch] = images.shape;
    const picks = new gw.data.Tensor(Array.from({ "length": batch * classes }, (_, index) => (index % classes === Math.floor(index / classes) % classes ? 1 : 0)), [batch, classes], { "dtype": x.dtype });
    const computation = new gw.ops.Computation({
        "models": [model],
        "call": (ops, given, chosen) => ops.gradients(ops.reduceSum(ops.mul(ops.cast(ops.predict(model, given), chosen.dtype), chosen)), [given])[0]
    });
    try {
        const gradient = await computation.run([x, picks]);
        const values = Float64Array.from(await gradient.data());
        gradient.dispose();
        return values;
    } finally {
        computation.dispose();
        [x, picks].forEach((tensor) => tensor.dispose());
    }
}

/**
 * One training step of `model` on the batch { x, y } (arrays: one, or one an input and one a
 * loss) through a loop of one's own: its training pass, fit()'s objective (ops.loss()), the
 * gradients with respect to its weights and its optimizer's update, in one Computation. Gives the
 * objective, a number.
 */
export async function stepThroughLoop(model, { x, y }) {
    const inputs = [x].flat().map(tensorOf);
    const targets = [y].flat().map(tensorOf);
    const computation = new gw.ops.Computation({
        "models": [model],
        "call": (ops, ...given) => {
            const outputs = ops.predict(model, given.slice(0, inputs.length), { "training": true });
            const loss = ops.loss(model, outputs, given.slice(inputs.length));
            ops.update(model, ops.gradients(loss, ops.weights(model)));
            return [loss];
        }
    });
    try {
        const [loss] = await computation.run([...inputs, ...targets]);
        const [value] = await loss.data();
        loss.dispose();
        return value;
    } finally {
        computation.dispose();
        [...inputs, ...targets].forEach((tensor) => tensor.dispose());
    }
}
