# Getting started

The general usage of GradWeaver, one topic per file, in reading order. 01 to 03, 07 to 15, `05-distributed/ipc.mjs` and the platform examples run today, for example `node examples/getting-started/01-first-model.mjs`. 04 is a mock-up of API that all works today, but its dataset is empty, so it does not run as it is; its last part needs two GPUs and Node 26.9 or later (`"vulkan"`). The other two files of 05 run on two machines, and need the `ws` package.

- [01-first-model.mjs](01-first-model.mjs): train, evaluate, predict
- [02-custom-layers.mjs](02-custom-layers.mjs): custom activation, layers and loss; several inputs and outputs
- [03-save-load-finetune.mjs](03-save-load-finetune.mjs): save, checkpoint, load, fine-tuning, export to PyTorch
- [04-backends.mjs](04-backends.mjs): choosing a backend, several GPUs, stopping early, device errors
- [05-distributed/](05-distributed/): training on a device of another GradWeaver instance: a GPU on another machine (WebSocket), or in another process (IPC)
- [06-platforms/](06-platforms/): the same model in Node.js (ES modules and CommonJS), Bun, Deno, the browser (WebGPU, WebGL only, a Web Worker) and Electron
- [07-custom-ops.mjs](07-custom-ops.mjs): ops of one's own, a kernel for a backend and a rewrite rule: how a plugin makes models faster without changing them
- [08-smaller-models.mjs](08-smaller-models.mjs): a trained model's weights in narrower float dtypes (FP8, FP4) for a smaller file: finding the narrowest that keep the accuracy, fine-tuning with them, saving and loading; and a model in bfloat16 from the start (`compile.precision`)
- [09-integer-weights.mjs](09-integer-weights.mjs): a trained model's matrices as int8 or int4 codes with a scale per channel: what rounding after training costs, and fine-tuning through the rounding instead (quantization-aware training)
- [10-training-options.mjs](10-training-options.mjs): the choices of training, compared on one network: Adam, SGD with momentum and a cosine learning-rate schedule, AdamW with label smoothing, Lion, and the starting weights of a tanh network (GlorotNormal, LecunNormal, HeNormal)
- [11-distribution.mjs](11-distribution.mjs): several devices for one model (`distribution`): training and evaluation balanced by what each device can do, and a model cut into sections because no device can hold it
- [12-from-pytorch/](12-from-pytorch/): a network trained in PyTorch, its weights loaded from a safetensors file in PyTorch's layout (`importWeights()`), its predictions checked against PyTorch's, and fine-tuned on new data
- [13-formats/](13-formats/): other tools' files both ways: a model to ONNX and back (bit for bit), to Keras and TensorFlow.js; a Keras model loaded whole from its `.keras` and trained on; a PyTorch state dict (`.pt`) read and loaded
- [14-ops-on-tensors.mjs](14-ops-on-tensors.mjs): ops on tensors outside a model: the builder's ops one at a time (`gw.ops.eager`), to prepare data or look at values; and a function of many ops compiled once and run in a loop on the GPU, nothing read back until the end (`gw.ops.Computation`)
- [15-gradients.mjs](15-gradients.mjs): gradients outside a model: a network written as a function of its weights, trained by a loop of one Computation per step (its loss, its gradients by `ops.gradients`, and Adam written in the step, on the GPU when there is one); then the trained network's derivative and second derivative with respect to its input, beside cos(x) and -sin(x)

The other categories apply this to kinds of data and tasks: see [all examples](../README.md).
