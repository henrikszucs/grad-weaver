# Image

Tasks with images as input, one folder each. An image is a tensor of shape `[height, width, channels]`, channels last: one channel for grey images, three (red, green, blue) for colour ones. Convolution layers take images like this; for Dense layers, a Flatten layer turns an image into one row of numbers (a grey image can then also be just `[height, width]`).

| Task | Also under | What it shows |
|---|---|---|
| [mnist/](mnist/) | Classification | handwritten digits: a convolutional network, a real dataset, training on the GPU, looking at the mistakes |
| [cifar10/](cifar10/) | Classification | colour photos of ten classes: a convolutional network, scaling each colour, what convolution layers do better than Dense layers, batch normalization and dropout, overfitting; and the same task with a residual network of 20 layers (`resnet.mjs`) |
| [vae/](vae/) | | a variational autoencoder on the MNIST digits: each image as two numbers, a layer that draws random numbers and adds a loss term, the decoder used on its own to draw digits that no one wrote |
| [diffusion/](diffusion/) | | a diffusion model on the MNIST digits: a small U-Net that takes noise out of images, averaged weights, and digits drawn from pure noise in 40 steps |
| [gan/](gan/) | | a GAN on the MNIST digits: a generator and a discriminator trained against each other, as two phases of one model |
| [adversarial/](adversarial/) | | what a trained network looks at, and how little it takes to fool it: the network run in a Computation with `ops.predict()`, gradients with respect to the image, a saliency map, and adversarial images (FGSM) that it gets wrong |
| [adversarial-training/](adversarial-training/) | | a network that is harder to fool: two copies of one network, one trained by `fit()` and one by a training loop of one's own that adds images moved to fool it at each step (`ops.update()`, the model's own optimizer), both measured on moved test images |
| [transfer-learning/](transfer-learning/) | Classification | a network reused for new classes: a model trained on five of CIFAR-10's classes, held in a new one (`gw.layers.Nested`) cut after its convolutions and frozen under a new last layer that learns the other five from 50 photos of each, then fine-tuned whole; twelve points more than the same network from scratch |
| [stable-diffusion/](stable-diffusion/) | | Stable Diffusion 1.5, pretrained: a sentence to a picture of 512 × 512 pixels, with three networks imported from their ONNX files (the model's files, 4.2 GB, are not downloaded; a GPU is needed) |
| [super-resolution/](super-resolution/) | Regression | photos made twice as large, after ESRGAN: a generator trained for the pixels, against a discriminator, and for what a pretrained VGG19 sees |
| [shapes/](shapes/) | Classification | circles, squares, triangles and crosses that the tutorial draws itself, so it needs no download |
| [denoising/](denoising/) | Regression | removing noise with a small network slid over the image, new noise in every epoch, PSNR, a blur to beat |

Run one with `node examples/image/<task>/main.mjs` (stable-diffusion takes the folder of the model's files as its argument).

A Dense layer has a weight for every pixel, so it must learn a shape at every place in the image. Convolution layers (`Conv2D`, with pooling layers after them) look for the same pattern everywhere, as the mnist and cifar10 tasks show. The denoising tutorial builds the same idea by hand: it applies one small network to every patch of the image.
