# Examples

Tutorials for GradWeaver, grouped by category. Run one with `node examples/<category>/<task>/main.mjs`, for example `node examples/image/mnist/main.mjs`. They import the package by name, which resolves to the built library in `dist/` (the pages import its browser build, `dist/gradweaver.browser.mjs`): it is committed, so they run right after cloning; after changing `src/`, rebuild it with `npm run build`.

Each category is a folder with a README and one folder per task. A task can belong to two categories: the MNIST digits are an image task and a classification task. It is stored once, in the folder of its kind of data (image, video, NLP) or, for plain numbers, of its kind of task (classification, regression), and the README of every category it belongs to lists it.

The tasks run in Node.js. Some use well-known datasets (MNIST, CIFAR-10, Iris, the Palmer penguins, Tiny Shakespeare), which come from the repository's [datasets/](../datasets/) folder: `npm run dependency` fills it, and a tutorial downloads what is missing. GPT-2 gets its published weights from there too (548 MB, downloaded when it first runs). The other tasks make up their data from a seed, so they need no download and print the same results on every run. Most train on the CPU (the `"js"` backend), which is the fastest for small networks; MNIST, the VAE, the diffusion model, the GAN, super-resolution, CIFAR-10, Shakespeare and GPT-2 use a GPU where there is one. One runs networks trained elsewhere and needs their files, which it does not download, and a GPU: Stable Diffusion (`image/stable-diffusion/`). All use only what GradWeaver has today: Dense and convolution layers (3-D too), pooling, dropout, normalization, embeddings, attention, an LSTM, and the op builder.

## Categories

- [Getting started](getting-started/): the general usage, from a first model to custom layers, saving and loading, backends, distributed training, platforms, ops of one's own, smaller models, the choices of training and weights from PyTorch
- [Image](image/): images as input
- [Video](video/): clips of several frames as input
- [NLP](nlp/): text as input, and text as output
- [Classification](classification/): the answer is one class out of a fixed set
- [Regression](regression/): the answer is a number, or many numbers, such as the pixels of an image

## All examples

| Example | Categories | What it shows |
|---|---|---|
| [01-first-model.mjs](getting-started/01-first-model.mjs) | Getting started | train, evaluate, predict |
| [02-custom-layers.mjs](getting-started/02-custom-layers.mjs) | Getting started | custom activation, layers and loss; several inputs and outputs |
| [03-save-load-finetune.mjs](getting-started/03-save-load-finetune.mjs) | Getting started | save, checkpoint, load, fine-tuning, export to PyTorch |
| [04-backends.mjs](getting-started/04-backends.mjs) | Getting started | choosing a backend, several GPUs, stopping early, device errors (a mock-up: its dataset is empty) |
| [05-distributed/](getting-started/05-distributed/) | Getting started | training with a GPU on another machine or in another process |
| [06-platforms/](getting-started/06-platforms/) | Getting started | the same model in Node.js, Bun, Deno, browsers and Electron |
| [07-custom-ops.mjs](getting-started/07-custom-ops.mjs) | Getting started | ops of one's own, a kernel for a backend and a rewrite rule |
| [08-smaller-models.mjs](getting-started/08-smaller-models.mjs) | Getting started | narrower float dtypes for a trained model's weights: a smaller file with the same accuracy; or a model narrow from the start (`compile.precision`) |
| [09-integer-weights.mjs](getting-started/09-integer-weights.mjs) | Getting started | int8 and int4 weights: rounded after training, or fine-tuned through the rounding |
| [10-training-options.mjs](getting-started/10-training-options.mjs) | Getting started | optimizers, learning rates and schedules, weight decay, label smoothing and starting weights, compared on one network |
| [11-distribution.mjs](getting-started/11-distribution.mjs) | Getting started | several devices for one model: the load balanced by their speed, or a model in sections that is too large for each of them |
| [12-from-pytorch/](getting-started/12-from-pytorch/) | Getting started | a network trained in PyTorch: its weights loaded, its predictions checked, fine-tuned on new data |
| [13-formats/](getting-started/13-formats/) | Getting started | other tools' files both ways: ONNX out and back, Keras and TensorFlow.js out, a `.keras` loaded whole and trained on, a `.pt` read and loaded |
| [image/mnist/](image/mnist/) | Image, Classification | handwritten digits: a convolutional network, a real dataset, training on the GPU, looking at the mistakes |
| [image/cifar10/](image/cifar10/) | Image, Classification | colour photos: a convolutional network, scaling each colour, batch normalization and dropout, overfitting; and a residual network of 20 layers (`resnet.mjs`): blocks with skip connections, a warm-up, weight decay, augmentation |
| [image/vae/](image/vae/) | Image | a variational autoencoder on the MNIST digits: a layer that draws random numbers and adds a loss term, the decoder used on its own, digits that no one wrote |
| [image/diffusion/](image/diffusion/) | Image | a diffusion model on the MNIST digits: a small U-Net told how noisy its input is, noise from the dataset's loader, averaged weights (`ema`), drawing digits from noise step by step |
| [image/gan/](image/gan/) | Image | a GAN on the MNIST digits: a generator and a discriminator as two `phases` of one model, shared layers, objectives as layers, averaged weights |
| [image/stable-diffusion/](image/stable-diffusion/) | Image | Stable Diffusion 1.5, pretrained, a sentence to a picture: `gw.model.import()` of ONNX files (one with 3.4 GB of weights beside it), CLIP's tokenizer, models that only predict, classifier-free guidance and a DDIM loop in JavaScript, a PNG written by hand |
| [image/super-resolution/](image/super-resolution/) | Image, Regression | photos made twice as large, after ESRGAN: dense blocks, `DepthToSpace`, a relativistic discriminator, several objectives in a phase, a perceptual loss on a VGG19 pretrained in PyTorch |
| [image/shapes/](image/shapes/) | Image, Classification | drawn shapes: images as input, without a download |
| [image/denoising/](image/denoising/) | Image, Regression | a small network slid over an image, new noise in every epoch, PSNR, a blur to beat |
| [video/motion/](video/motion/) | Video, Classification | clips as input, why one frame is not enough, 3-D convolutions, global pooling |
| [video/slow-motion/](video/slow-motion/) | Video, Regression | making up the frame between two frames, two simple methods to beat |
| [video/live-filter/](video/live-filter/) | Video, Regression | images in and out of tensors, a filter learned from pixels and run on frames, a browser page whose frames never leave the GPU |
| [nlp/sentiment/](nlp/sentiment/) | NLP, Classification | text to numbers, a bag of words with word pairs, binary cross-entropy |
| [nlp/shakespeare/](nlp/shakespeare/) | NLP | a small Transformer: attention with a causal mask, positions, residual connections, a loss at every position, AdamW; and the same task with an LSTM (`lstm.mjs`) |
| [nlp/gpt2/](nlp/gpt2/) | NLP | GPT-2 small with its published weights: a network built to fit a published model, weights from a safetensors file, the byte-pair tokenizer, the likeliest next tokens, writing with `generate()` |
| [nlp/text-generation/](nlp/text-generation/) | NLP | characters as input, an Embedding layer, writing with a trained network, temperature |
| [classification/iris/](classification/iris/) | Classification | the classic first dataset: a CSV file, a fair test set, scaling, a confusion matrix |
| [classification/penguins/](classification/penguins/) | Classification | preparing real data: incomplete rows, one-hot encoding, different units |
| [classification/rare-faults/](classification/rare-faults/) | Classification | a rare class: precision, recall, F1 and AUC, class weights, early stopping |
| [classification/spirals/](classification/spirals/) | Classification | softmax cross-entropy and accuracy explained, a map of what the network learned |
| [regression/house-prices/](regression/house-prices/) | Regression | scaling inputs and answers, the error in euros, a learning rate that falls, a simple guess to beat |

## Writing an example

The rules the examples keep:

- `getting-started/` is the general usage, in reading order. `01-first-model.mjs`, `02-custom-layers.mjs`, `03-save-load-finetune.mjs`, `07-custom-ops.mjs` (ops of one's own, a kernel and a rewrite rule, as a plugin would bring them), `08-smaller-models.mjs` (`gw.precision`: a smaller file with the same accuracy), `09-integer-weights.mjs` (int8 and int4 weights, fine-tuned through their rounding), `10-training-options.mjs` (optimizers, schedules, losses and initializers compared; seeded, so it prints the same numbers on every run), `11-distribution.mjs`, `12-from-pytorch/main.mjs` (weights from PyTorch; its `train.py` made the committed files it reads) and `13-formats/main.mjs` (other tools' files both ways; its `make_keras.py` and `make_pytorch.py` made the committed files it reads; with `train.py`, the only Python in the examples) run (`npm run build`, then `node examples/getting-started/<file>`; they import the package by name, which resolves to `dist/`; `03` writes to a new folder in the system temporary folder). `04` is a mock-up of API that is partly not implemented yet and says so in its first line; update that line when it starts to work. `05-distributed/ipc.mjs` runs (a child process offers its resource over IPC, the parent trains on it); its other two files run on two machines and need the `ws` package, which is not a dependency. `06-platforms/` runs one shared demo (`shared/demo.mjs`) on each platform: Node.js (ES modules and CommonJS; Bun runs the same file), Deno (`deno.json` maps "gradweaver" to `dist/`), three browser pages (WebGPU, WebGL only, Web Worker; served by its `serve.mjs`) and Electron. The demo takes `gw` as an argument rather than importing it, so that the CommonJS example does not load a second copy of the library. Its code avoids `using` declarations, which not every browser parses yet. The platform examples pick the fastest backend their platform has: `"webgpu"` where WebGPU is available, in a browser without it `"webgl2"` or `"webgl"`, the CPU otherwise.
- The other categories are kinds of data (`image/`, `video/`, `nlp/`) and kinds of task (`classification/`, `regression/`). A category folder holds only its README and one folder per task (`image/mnist/`, `classification/iris/`, ...). A task may belong to two categories (MNIST is an image and a classification task). It is stored once, in the folder of its data, or of its kind of task when its data is plain numbers, and the README of every category it belongs to lists it, as does `examples/README.md`: update them all when adding a task.
- A task folder holds `main.mjs`, the tutorial (run as `node examples/<category>/<task>/main.mjs`), and a README if it has more to say (one for every real dataset). A task that also runs as a browser page holds the page beside it, and the model that both share in a file of its own: `video/live-filter/` has `index.html` with `page.mjs`, and `model.mjs`, which `main.mjs` and the page import; `nlp/gpt2/` has a `model.mjs` too, which a test runs against PyTorch (`tests/reference/gpt2.test.js`). Another network for the same task, worth comparing, is a tutorial of its own beside `main.mjs`, named after it: `nlp/shakespeare/lstm.mjs`, an LSTM next to the Transformer. It imports nothing from another example and defines what it needs (a seeded random generator, a loss or metric of its own), so that it reads on its own; a real dataset is the exception, which it loads from `datasets/index.mjs`. It uses only implemented API.
- Data: a task without a real dataset makes its data from a seed, so it prints the same results on every run, and it trains in a few seconds on the default `"js"` backend. A task with a real dataset loads it from `datasets/` (the one place for datasets), whose README names the source, license and citation of each; the task's README links there. MNIST, the VAE, the diffusion model, the GAN, super-resolution, CIFAR-10, Shakespeare and GPT-2 pick their backend with `"auto"`, so they run on a GPU where there is one, and stay usable on the CPU (CIFAR-10 and Shakespeare train on less data there; GPT-2 reads a shorter context). A published model's weights are loaded from `datasets/` as a dataset is (`nlp/gpt2/`), and the task's README names their source and license.
- CI runs every task that trains in seconds on a CPU, so add a new one to `.github/workflows/ci.yml`.
- Tutorials use the built-in losses, metrics and layers. `image/denoising/` and `video/slow-motion/` build their "small network slid over an image" by hand on purpose: it is exactly a `Conv2D` with a 5 × 5 kernel followed by 1 × 1 convolutions, but trained on random patches instead of whole images it stays fast on CI's CPU. They say so.
- All examples are linted by `npm run lint`.
