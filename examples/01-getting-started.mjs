// Mock-up: this shows the planned API. The library is not implemented yet, so it does not run.
//
// Train a small network on the CPU, then evaluate it and make a prediction.

import gw from "gradweaver";

// 1. Describe the network. connect() returns the layer, so layers can be chained.
const input = new gw.layers.Input({ "shape": [784] });
const hidden = new gw.layers.Dense({ "units": 128, "activation": "relu" }).connect(input);
const output = new gw.layers.Dense({ "units": 10 }).connect(hidden);

// 2. Create the model. With no "resources", it runs on the built-in "js" (CPU) backend.
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 })
});

// 3. Describe the data. The loader turns one definition into one sample (no batch dimension).
const dataset = new gw.data.Dataset(async (item) => {
    const pixels = await fetch(item.image).then((response) => response.arrayBuffer());
    const label = new Float32Array(10);
    label[item.digit] = 1;
    return {
        "x": new gw.data.Tensor(new Float32Array(pixels), [784]),
        "y": new gw.data.Tensor(label, [10])
    };
}, { "batch": 32, "shuffle": true, "seed": 42 });

dataset.add(
    { "image": "digits/0001.bin", "digit": 5 },
    { "image": "digits/0002.bin", "digit": 0 }
    // ...
);
const validation = dataset.split(0.2);

// 4. Train.
const history = await model.fit(dataset, {
    "epochs": 10,
    "validationData": validation,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            console.log(`epoch ${epoch}: loss ${logs.losses.train[0]}, val loss ${logs.losses.val[0]}`);
        }
    }
});
console.log(`trained for ${history.length} epochs`);

// 5. Evaluate.
const result = await model.evaluate(validation);
console.log(`final loss: ${result.losses[0]}`);

// 6. Predict. Inputs to predict() include the batch dimension.
//    "using" frees the tensors at the end of the block.
{
    using image = new gw.data.Tensor(new Float32Array(784), [1, 784]);
    using scores = await model.predict(image);
    console.log(await scores.data());
}

// 7. Free the model's memory.
await model.dispose();
