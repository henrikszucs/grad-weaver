// Train a small network on the CPU, then evaluate it and make a prediction.
//
// Run it:  npm run build && node examples/getting-started/01-first-model.mjs
//
// The data is made up here, so the example needs no files: each "image" is 8 x 8 pixels of
// noise with one bright row, and the network learns which row it is.

import gw from "gradweaver";

const SIZE = 8;

function makeImage(row) {
    const pixels = new Float32Array(SIZE * SIZE);
    for (let i = 0; i < pixels.length; i++) {
        pixels[i] = Math.random() * 0.3;
    }
    for (let column = 0; column < SIZE; column++) {
        pixels[row * SIZE + column] += 0.7;
    }
    return pixels;
}

// 1. Describe the network. connect() returns the layer, so layers can be chained.
const input = new gw.layers.Input({ "shape": [SIZE * SIZE] });
const hidden = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(input);
const output = new gw.layers.Dense({ "units": SIZE }).connect(hidden);

// 2. Create the model. With no "resources", it runs on the built-in "js" (CPU) backend.
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
});

// 3. Describe the data. The loader turns one definition into one sample (no batch dimension).
//    Here a definition is just the number of the bright row; a real loader would read a file.
const dataset = new gw.data.Dataset(async (row) => {
    const label = new Float32Array(SIZE);
    label[row] = 1;
    return {
        "x": new gw.data.Tensor(makeImage(row), [SIZE * SIZE]),
        "y": new gw.data.Tensor(label, [SIZE])
    };
}, { "batch": 32, "shuffle": true, "seed": 42 });

for (let i = 0; i < 400; i++) {
    dataset.add(i % SIZE);
}
const validation = dataset.split(0.2);

// 4. Train.
const history = await model.fit(dataset, {
    "epochs": 10,
    "validationData": validation,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            console.log(`epoch ${epoch}: loss ${logs.losses.train[0].toFixed(4)}, val loss ${logs.losses.val[0].toFixed(4)}`);
        }
    }
});
console.log(`trained for ${history.length} epochs`);

// 5. Evaluate.
const result = await model.evaluate(validation);
console.log(`final loss: ${result.losses[0].toFixed(4)}`);

// 6. Predict. Inputs to predict() include the batch dimension.
//    "using" frees the tensors at the end of the block.
{
    using image = new gw.data.Tensor(makeImage(5), [1, SIZE * SIZE]);
    using scores = await model.predict(image);
    const values = Array.from(await scores.data());
    console.log(`bright row 5 is predicted as row ${values.indexOf(Math.max(...values))}`);
}

// 7. Free the model's memory.
await model.dispose();
