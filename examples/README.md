# Examples

Tutorials for GradWeaver, grouped by category. Run one with `node examples/<category>/<task>/main.mjs`, for example `node examples/image/mnist/main.mjs`. They import the package by name, which resolves to the built library in `dist/`: it is committed, so they run right after cloning; after changing `src/`, rebuild it with `npm run build`.

Each category is a folder with a README and one folder per task. A task can belong to two categories: the MNIST digits are an image task and a classification task. It is stored once, in the folder of its kind of data (image, video, NLP) or, for plain numbers, of its kind of task (classification, regression), and the README of every category it belongs to lists it.

The tasks run in Node.js. Some use well-known datasets (MNIST, CIFAR-10, Iris, the Palmer penguins, Tiny Shakespeare), which come from the repository's [datasets/](../datasets/) folder: `npm run dependency` fills it, and a tutorial downloads what is missing. The other tasks make up their data from a seed, so they need no download and print the same results on every run. Most train on the CPU (the `"js"` backend), which is the fastest for small networks; MNIST, CIFAR-10 and Shakespeare use a GPU where there is one. All use only what GradWeaver has today: Dense and convolution layers, pooling, dropout, normalization, embeddings, attention, and the op builder.

## Categories

- [Getting started](getting-started/): the general usage, from a first model to custom layers, saving and loading, backends, distributed training, platforms and ops of one's own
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
| [04-backends.mjs](getting-started/04-backends.mjs) | Getting started | choosing a backend, several GPUs, stopping early, device errors (planned API) |
| [05-distributed/](getting-started/05-distributed/) | Getting started | training with a GPU on another machine or in another process |
| [06-platforms/](getting-started/06-platforms/) | Getting started | the same model in Node.js, Bun, Deno, browsers and Electron |
| [07-custom-ops.mjs](getting-started/07-custom-ops.mjs) | Getting started | ops of one's own, a kernel for a backend and a rewrite rule |
| [08-smaller-models.mjs](getting-started/08-smaller-models.mjs) | Getting started | narrower float dtypes for a trained model's weights: a smaller file with the same accuracy |
| [image/mnist/](image/mnist/) | Image, Classification | handwritten digits: a convolutional network, a real dataset, training on the GPU, looking at the mistakes |
| [image/cifar10/](image/cifar10/) | Image, Classification | colour photos: a convolutional network, scaling each colour, batch normalization and dropout, overfitting |
| [image/shapes/](image/shapes/) | Image, Classification | drawn shapes: images as input, without a download |
| [image/denoising/](image/denoising/) | Image, Regression | a small network slid over an image, new noise in every epoch, PSNR, a blur to beat |
| [video/motion/](video/motion/) | Video, Classification | clips as input, why one frame is not enough |
| [video/slow-motion/](video/slow-motion/) | Video, Regression | making up the frame between two frames, two simple methods to beat |
| [nlp/sentiment/](nlp/sentiment/) | NLP, Classification | text to numbers, a bag of words with word pairs, binary cross-entropy |
| [nlp/shakespeare/](nlp/shakespeare/) | NLP | a small Transformer: attention with a causal mask, positions, residual connections, a loss at every position, AdamW |
| [nlp/text-generation/](nlp/text-generation/) | NLP | characters as input, an Embedding layer, writing with a trained network, temperature |
| [classification/iris/](classification/iris/) | Classification | the classic first dataset: a CSV file, a fair test set, scaling, a confusion matrix |
| [classification/penguins/](classification/penguins/) | Classification | preparing real data: incomplete rows, one-hot encoding, different units |
| [classification/spirals/](classification/spirals/) | Classification | softmax cross-entropy and accuracy explained, a map of what the network learned |
| [regression/house-prices/](regression/house-prices/) | Regression | scaling inputs and answers, the error in euros, a learning rate that falls, a simple guess to beat |
