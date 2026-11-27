# WebDL

Platform-independent neural network library for training and inference.

## Features
- 🚀 Hardware independent (CPU, WebGL, WebGPU)
- 🌐 Distributed training across multiple devices
- 🎯 Keras-like API
- 🧩 Custom layer support
- 🔄 PyTorch model export

## Installation

```js
// Option A: Named exports
import WebWeaver from "dist/gradweaver.mjs";

// Option B: Default export
const WebWeaver = require("dist/gradweaver.cjs");
```

## Getting started
```js
import gw from "src/gradweaver.mjs";

// Add backend
await gw.backend.addResource({
    "id": "cpu",         // optional, generated if not provided
    "protocol": "js"
});

// Create Layers
const input = new gw.layers.Flatten({ "shape": [128] });

const dense = new gw.layers.Dense({ 
    "units": 128,
    "activation": "relu",
    "kernelInitializer": gw.initializers.HeNormal()
});

const output = new gw.layers.Dense({ "units": 10 });

// Connect layers
dense.connect(input);
output.connect(dense);

// Create model
let myModel = await gw.model.create({
    "inputs": [input],

    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "metrics": [new gw.metrics.PSNR()],
    "lossWeights": [1.0],

    "optimizer": gw.optimizers.Adam({
        "learningRate": 0.001
    }),
    "resources": ["cpu"]
});


// Create datasets
const trainDataset = new gw.data.Dataset(async (data) => {
    // Handling async data natively
    const xBuffer = await fetch(data.lr).then(r => r.arrayBuffer());
    const yBuffer = await fetch(data.hr).then(r => r.arrayBuffer());
    
    // Returning structured Tensors 
    return {
        "x": new gw.data.Tensor(new Float32Array(xBuffer), [128]),
        "y": new gw.data.Tensor(new Float32Array(yBuffer), [10])
    };
}, {
    "seed": 42,
    "cacheMemory": 1024 * 1024,
    "batch": 32,
    "shuffle": true
});

// Add data definitions
trainDataset.add({ "lr": "lr/image00.png", "hr": "hr/image00.png" });

// Validation dataset
const valDataset = trainDataset.split(0.2); // e.g., take 20% for validation

// Training loop with Callbacks
await myModel.fit(trainDataset, {
    "epochs": 10,
    "validationData": valDataset,
    "callbacks": {
        onEpochEnd: (epoch, logs) => {
            console.log(`Epoch ${epoch} - Loss: ${logs.losses.train[0]}, Val Loss: ${logs.losses.val[0]}`);
            console.log(`Epoch ${epoch} - Metric: ${logs.metrics.train[0]}, Val Metric: ${logs.metrics.val[0]}`);
        }
    }
});

// Evaluation
const logs = await myModel.evaluate(valDataset);
console.log(`Final evaluation loss: ${logs.losses[0]}, PSNR: ${logs.metrics[0]}`);

// Inference
const prediction = await myModel.predict(new gw.data.Tensor(..., [1, 128]));

// Export model weights and architecture
await myModel.export((chunck) => {
    console.log(chunck)
});


```