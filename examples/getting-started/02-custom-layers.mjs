// Run it:  node examples/getting-started/02-custom-layers.mjs
//
// Custom activation, custom layers (with and without weights), a layer with two inputs,
// a custom loss and a model with two outputs. Everything is written with the same op builder,
// so it runs on every backend without writing any backend code.

import gw from "gradweaver";

// A custom activation, registered under a name: x clipped to the range from -1 to 1.
gw.activations.define("hardTanh", (x, ops) => ops.clip(x, -1, 1));

// A layer without weights and with two inputs. (gw.layers.Add is the built-in one; this shows how
// a layer is written.)
class Sum extends gw.layers.Layer {
    call([a, b], ops) {
        return ops.add(a, b);
    }
}

// A layer with a weight. Variables are declared in build() and read in call().
class Scale extends gw.layers.Layer {
    constructor(options = {}) {
        super(options);
        this.decay = options.decay ?? 0;
    }

    build([inputShape]) {
        // One factor per feature, starting at 1: the layer first passes its input through.
        this.factor = this.addVariable("factor", [inputShape.at(-1)], { "initializer": new gw.initializers.Ones() });
    }

    call([x], ops, context) {
        const factor = ops.read(this.factor);
        if (context.training && this.decay > 0) {
            // An extra loss term: keep the factors small.
            context.addLoss(ops.mul(this.decay, ops.reduceSum(ops.mul(factor, factor))));
        }
        return ops.mul(x, factor);
    }
}

// A custom loss returns one value per sample.
class MeanAbsoluteError extends gw.losses.Loss {
    call(yTrue, yPred, ops) {
        return ops.reduceMean(ops.abs(ops.sub(yTrue, yPred)), [1]);
    }
}

// A network with a skip connection and two outputs:
//
//   input -> first -> second -> scaled -> sum -> classes
//              \_______________________/    \-> quality
const input = new gw.layers.Input({ "shape": [64] });
const first = new gw.layers.Dense({ "units": 64, "activation": "hardTanh" }).connect(input);
const second = new gw.layers.Dense({ "units": 64, "activation": "hardTanh" }).connect(first);
const scaled = new Scale({ "decay": 0.0001 }).connect(second);
const sum = new Sum().connect(first, scaled);
const classes = new gw.layers.Dense({ "units": 10, "name": "classes" }).connect(sum);
const quality = new gw.layers.Dense({ "units": 1, "name": "quality" }).connect(sum);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [classes, quality],
    // One loss per output, in the same order.
    "losses": [new gw.losses.MeanSquaredError(), new MeanAbsoluteError()],
    "lossWeights": [1.0, 0.5],
    // A metric names the output it measures.
    "metrics": [new gw.metrics.PSNR({ "output": 0 })],
    "optimizer": new gw.optimizers.Adam({
        // The learning rate can follow a schedule.
        "learningRate": (step) => 0.001 * Math.min(1, step / 500),
        "clipNorm": 1.0
    })
});

// With two outputs, "y" is an array in the order of "outputs".
const dataset = new gw.data.Dataset(async (item) => ({
    "x": new gw.data.Tensor(item.features, [64]),
    "y": [
        new gw.data.Tensor(item.classes, [10]),
        new gw.data.Tensor([item.quality], [1])
    ]
}), { "batch": 16 });

dataset.add({ "features": new Float32Array(64), "classes": new Float32Array(10), "quality": 0.7 });

await model.fit(dataset, { "epochs": 5 });

// predict() returns an array when it is given an array.
using features = new gw.data.Tensor(new Float32Array(64), [1, 64]);
const [classScores, qualityScore] = await model.predict([features]);
console.log(await classScores.data(), await qualityScore.data());
classScores.dispose();
qualityScore.dispose();

await model.dispose();
