# GradWeaver

Build and train neural networks in JavaScript, and run the same model on whatever hardware is there: the CPU, WebAssembly, WebGPU, WebGL, Vulkan or CUDA, in Node.js, Deno, Bun and the browser.

[![npm](https://img.shields.io/npm/v/gradweaver)](https://www.npmjs.com/package/gradweaver)
[![License: MIT](https://img.shields.io/npm/l/gradweaver)](LICENSE)

**[Website](https://gradweaver.org/)** · [Documentation](https://gradweaver.org/#/docs) · [Lessons](https://gradweaver.org/#/learn) · [Demos](https://gradweaver.org/#/demos) · [News](https://gradweaver.org/#/news) · [Examples](examples/README.md)

> **Early development:** the API may still change before version 1.0.

## Features

- **One model, any hardware:** the same code runs on the CPU or a GPU; only the speed changes ([backends](https://gradweaver.org/#/docs/backends))
- **Keras-like API:** connect layers, then `fit()`, `evaluate()` and `predict()` ([models and training](https://gradweaver.org/#/docs/models))
- **Several devices at once:** train one model on a GPU and the CPU together, or on another computer's GPU ([distributed computation](https://gradweaver.org/#/docs/backends/several))
- **Generative models:** text generation token by token, GANs, VAEs and diffusion ([text generation](https://gradweaver.org/#/docs/generation))
- **Other tools' files:** import and export ONNX, Keras and TensorFlow.js models, export to PyTorch, read PyTorch, safetensors and NumPy files ([formats](https://gradweaver.org/#/docs/formats))
- **Smaller models:** weights in float16, bfloat16, FP8 or FP4, or as int8 and int4 ([saving and smaller models](https://gradweaver.org/#/docs/saving))
- **Ops on tensors:** every op runs on tensors directly, on the CPU or a GPU ([ops on tensors](https://gradweaver.org/#/docs/tensor-ops))
- **Extensible:** layers, losses, metrics, ops and kernels of your own ([custom layers and ops](https://gradweaver.org/#/docs/custom))
- **Tested beside PyTorch:** 19 well-known networks, from ResNet to GPT-2, match PyTorch's results from the same weights ([real networks](https://gradweaver.org/#/docs/comparison/real-networks))

## Install

```sh
npm install gradweaver
```

It runs in Node.js 24 or later, Bun and Deno (`deno add npm:gradweaver`), has no dependencies, and comes with TypeScript declarations. For WebGPU in Node.js, also run `npm install webgpu`; Node.js 26.9 or later reaches Vulkan and CUDA without a package.

In a browser, without a bundler:

```html
<script type="module">
    import gw from "https://cdn.jsdelivr.net/npm/gradweaver/dist/gradweaver.browser.mjs";
</script>
```

Import maps, bundlers and Deno: [installing](https://gradweaver.org/#/docs/getting-started/install).

## Getting started

A network that learns y = x². Save it as `first.mjs` and run `node first.mjs`:

```js
import gw from "gradweaver";

// 1. Layers: one number in, 32 hidden units, one number out
const input = new gw.layers.Input({ "shape": [1] });
const hidden = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(input);
const output = new gw.layers.Dense({ "units": 1 }).connect(hidden);

// 2. The model: what it measures, and how it learns
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
});

// 3. Data: samples of y = x² between -1 and 1
const data = new gw.data.Dataset(async (x) => ({
    "x": new gw.data.Tensor([x], [1]),
    "y": new gw.data.Tensor([x * x], [1])
}), { "batch": 32, "shuffle": true });
for (let i = 0; i < 512; i++) {
    data.add(i / 256 - 1);
}

// 4. Train, then predict (a batch of one sample)
await model.fit(data, { "epochs": 30 });
using question = new gw.data.Tensor([0.5], [1, 1]);
using answer = await model.predict(question);
console.log(await answer.data());   // about 0.25

await model.dispose();
```

To train on a GPU, add a resource and give it to the model:

```js
const gpu = await gw.backend.addResource({ "backend": "auto" });   // the fastest backend here
const model = await gw.model.create({ /* ...as above */ "resources": [gpu] });
```

Ops run on tensors directly, too:

```js
import gw from "gradweaver";

using a = new gw.data.Tensor([1, 2, 3, 4], [2, 2]);
using product = await gw.ops.eager.matmul(a, a);
console.log(await product.data());   // [7, 10, 15, 22]
```

Next: [the walkthrough](https://gradweaver.org/#/docs/getting-started), [the examples](examples/README.md), or, if you are new to machine learning, [the lessons](https://gradweaver.org/#/learn).

## Backends

| Backend | Hardware | Runs in | Speed |
|---|---|---|---|
| `"js"` | CPU | Everywhere | 1× (one thread), 3.5× (eight) |
| `"wasm"` | CPU, WebAssembly SIMD | Everywhere | 2.5× (one thread), 10× (eight) |
| `"webgl"` | GPU, WebGL 1 | Older browsers | 20× |
| `"webgl2"` | GPU, WebGL 2 | Browsers without WebGPU | 45× |
| `"webgpu"` | GPU, WebGPU | Browsers, Node.js (with the `webgpu` package), Deno | 90× |
| `"cuda"` | NVIDIA GPUs | Node.js 26.9 or later, Deno and Bun, on Windows and Linux | 110× |
| `"vulkan"` | GPUs of every vendor | Node.js 26.9 or later, Deno and Bun, on Windows and Linux | 120× |

`"auto"` picks the fastest one available. Speed is a rough average: how many times as fast as `"js"` on one thread each trains small networks, on a desktop with an NVIDIA RTX 3090. Tested on Windows and Linux; not yet on macOS, Safari, phones, or a GPU on a native Linux.

More: [backends and devices](https://gradweaver.org/#/docs/backends), [platforms](https://gradweaver.org/#/docs/backends/platforms).

## Examples

Tutorials by task in [examples/](examples/README.md). In a clone of this repository, run one with Node.js, as `node examples/getting-started/01-first-model.mjs`; those that train on a well-known dataset need it downloaded first, with `npm run dependency -- --datasets`.

- [Getting started](examples/getting-started/): a first model, saving and loading, backends, several devices, custom layers and ops, smaller models, a network from PyTorch, ops on tensors
- [Image](examples/image/): MNIST, CIFAR-10, a VAE, a GAN, a diffusion model, Stable Diffusion, a network reused for new classes
- [Video](examples/video/): the direction of a movement, slow motion, a live filter
- [NLP](examples/nlp/): whether a review is positive, a small Transformer and an LSTM that write like Shakespeare, GPT-2
- [Classification](examples/classification/) and [regression](examples/regression/): Iris, penguins, house prices and more

## Development

```sh
git clone https://github.com/henrikszucs/grad-weaver.git
cd grad-weaver
npm install       # the development tools
npm test          # the fast tests (about 30 seconds)
npm run build     # rebuilds dist/ after a change to src/
```

The built library (`dist/`) is committed, so a clone runs without a build. The GPU, browser and PyTorch tests, the datasets and the benchmarks: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
