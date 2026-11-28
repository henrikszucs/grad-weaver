# GradWeaver

Platform-independent neural network library for training and inference.

> **Status:** early development. Training works on the CPU and, through WebGPU, on a GPU: the example below runs, with data of your own in place of the fetched files. Models are saved and loaded with their weights, and checkpoints resume training exactly. Steps are compiled for the device (merged work, fused element-wise kernels, reused memory). For WebGPU in Node, install the `webgpu` package (`npm install webgpu`); browsers and Deno have WebGPU built in. Not implemented yet: export to PyTorch, the other GPU backends (WebGL, CUDA, ROCm), and distributed training. Run `npm run build` first, then try `node examples/01-getting-started.mjs`.

## Features
- 🚀 Hardware independent (CPU, WebGL, WebGPU)
- 🌐 Distributed training across multiple devices
- 🎯 Keras-like API
- 🧩 Custom layer support
- 🔄 PyTorch model export

## Installation

```js
// Option A: ES module
import gw from "gradweaver";
// or only the namespaces you need
import { layers, model } from "gradweaver";

// Option B: CommonJS
const gw = require("gradweaver");
```

## Getting started
```js
import gw from "gradweaver";

// Add backend (optional: without it, models run on the built-in "js" CPU backend)
await gw.backend.addResource({
    "id": "cpu",         // optional, generated if not provided
    "backend": "js"
});

// Create Layers
const input = new gw.layers.Flatten({ "shape": [128] });

const dense = new gw.layers.Dense({
    "units": 128,
    "activation": "relu",
    "kernelInitializer": new gw.initializers.HeNormal()
});

const output = new gw.layers.Dense({ "units": 10 });

// Connect layers
dense.connect(input);
output.connect(dense);

// Create model
const myModel = await gw.model.create({
    "inputs": [input],

    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "metrics": [new gw.metrics.PSNR()],
    "lossWeights": [1.0],

    "optimizer": new gw.optimizers.Adam({
        "learningRate": 0.001
    }),
    "resources": ["cpu"]
});


// Create datasets
const trainDataset = new gw.data.Dataset(async (data) => {
    // Handling async data natively
    const xBuffer = await fetch(data.lr).then(r => r.arrayBuffer());
    const yBuffer = await fetch(data.hr).then(r => r.arrayBuffer());

    // Returning one sample as structured Tensors (no batch dimension)
    return {
        "x": new gw.data.Tensor(new Float32Array(xBuffer), [128]),
        "y": new gw.data.Tensor(new Float32Array(yBuffer), [10])
    };
}, {
    "seed": 42,
    "cacheMemory": 1024 * 1024,   // bytes
    "batch": 32,
    "shuffle": true
});

// Add data definitions: one per sample
trainDataset.add(
    { "lr": "lr/image00.png", "hr": "hr/image00.png" },
    { "lr": "lr/image01.png", "hr": "hr/image01.png" },
    { "lr": "lr/image02.png", "hr": "hr/image02.png" },
    { "lr": "lr/image03.png", "hr": "hr/image03.png" },
    { "lr": "lr/image04.png", "hr": "hr/image04.png" }
);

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

// Inference (inputs include the batch dimension)
const prediction = await myModel.predict(new gw.data.Tensor(new Float32Array(128), [1, 128]));
console.log(await prediction.data());
prediction.dispose();

// Save the model: the chunks of the file "model.gw", in order. examples/03-save-load-finetune.mjs
// writes them to disk and loads the model again.
await myModel.export((chunk, file) => {
    console.log(file, chunk);
});

// Free the model's memory
await myModel.dispose();
```

## More examples

One topic per file, in [examples/](examples/). The first three run today (`npm run build`, then `node examples/<file>`), and so do the platform examples; the others show API that is planned but not implemented yet.

- [01-getting-started.mjs](examples/01-getting-started.mjs): train, evaluate, predict
- [02-custom-layers.mjs](examples/02-custom-layers.mjs): custom activation, layers and loss; several inputs and outputs
- [03-save-load-finetune.mjs](examples/03-save-load-finetune.mjs): save, checkpoint, load, fine-tuning (PyTorch export is planned)
- [04-backends.mjs](examples/04-backends.mjs): choosing a backend, several GPUs, stopping early, device errors
- [05-distributed/](examples/05-distributed/): training together with a GPU on another machine (WebSocket) or in another process (IPC)
- [06-platforms/](examples/06-platforms/): the same model in Node.js (ES modules and CommonJS), Bun, Deno, the browser (WebGPU, WebGL only, a Web Worker) and Electron
