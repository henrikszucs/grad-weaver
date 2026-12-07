# The demos' data and weights

The files the website's demos (`#/demos`) fetch. They are made from the datasets of the repository (`datasets/`) by the scripts in `src/website/demos/`; the website's `README.md` says how.

## data/

The first images of two datasets, in the datasets' own IDX format (as the originals are), gzipped:

| Files | Images | Source | License |
|---|---|---|---|
| `mnist-train-*.idx.gz`, `mnist-test-*.idx.gz` | the first 10,000 training images and the first 1,000 test images, with their labels | [MNIST](http://yann.lecun.com/exdb/mnist/), by Yann LeCun, Corinna Cortes and Christopher J. C. Burges | CC BY-SA 3.0 |
| `fashion-mnist-train-*.idx.gz`, `fashion-mnist-test-*.idx.gz` | the first 5,000 training images and the first 1,000 test images, with their labels | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), by Han Xiao, Kashif Rasul and Roland Vollgraf (Zalando Research) | MIT |

The images are unchanged: 28 × 28 grey pixels, 0 black to 255 white.

## models/

GradWeaver model files (`.gw`) of the networks in `js/demos/networks.js`, trained on all 60,000 training images of their dataset:

- `mnist.gw`, `fashion-mnist.gw`: the classifiers.
- `diffusion.gw`: the network of the diffusion demo, which estimates the noise in a picture of clothing, told the kind of clothing (or not, 15% of the time, for guidance).

Their weights are stored as int8, a quarter of the size of float32.
