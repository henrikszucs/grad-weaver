# CIFAR-10

Tell ten classes of objects apart in small colour photos: aeroplanes, cars, birds, cats, deer, dogs, frogs, horses, ships and lorries. 60,000 images of 32 × 32 pixels, 6,000 per class. Much harder than MNIST: the objects differ in pose, colour, size and background. A network of Dense layers gets about 52% of the 10,000 test images right (guessing would get 10%); convolution layers, which are planned, do much better on photos like these.

Run it: `npm run build`, then `node examples/image/cifar10/main.mjs`. On a GPU it trains in under a minute (in Node, the `webgpu` package must be installed: `npm install webgpu`). The CPU is much slower, so there the tutorial trains on 10,000 of the images for 3 epochs, which takes about four minutes and gets about 42% right.

- [main.mjs](main.mjs): the tutorial: colour images as input, scaling each colour, overfitting, the accuracy per class, the most common mistakes

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm install` fills; `loadCifar10()` downloads it (163 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
