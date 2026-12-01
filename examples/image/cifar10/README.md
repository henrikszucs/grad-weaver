# CIFAR-10

Tell ten classes of objects apart in small colour photos: aeroplanes, cars, birds, cats, deer, dogs, frogs, horses, ships and lorries. 60,000 images of 32 × 32 pixels, 6,000 per class. Much harder than MNIST: the objects differ in pose, colour, size and background. A small convolutional network with batch normalization and dropout gets about 72% of the 10,000 test images right after four epochs (guessing would get 10%; without those two layers the network gets about 70%). A network of Dense layers alone gets about 51%: it has a weight for every pixel, while a convolution layer looks for the same patterns everywhere in the image.

Run it: `npm run build`, then `node examples/image/cifar10/main.mjs`. On a GPU it trains in about 8 seconds (in Node, the `webgpu` package must be installed: `npm install webgpu`). The CPU is much slower, so there the tutorial trains on 2,000 of the images for 3 epochs and measures on 1,000 test images, which takes about four minutes and gets about 39% right. On so few images, dropout costs a little: it pays off when there is more to learn from.

- [main.mjs](main.mjs): the tutorial: colour images as input, scaling each colour, a convolutional network and what it does better than Dense layers, batch normalization and dropout, overfitting, the accuracy per class, the most common mistakes

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadCifar10()` downloads it (163 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
