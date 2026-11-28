# Image

Tasks with images as input, one folder each. An image is a tensor of shape `[height, width]` for grey images, or `[colours, height, width]` for colour ones. A Flatten layer turns it into one row of numbers for the Dense layers.

| Task | Also under | What it shows |
|---|---|---|
| [mnist/](mnist/) | Classification | handwritten digits: a real dataset downloaded once, training on the GPU, looking at the mistakes |
| [cifar10/](cifar10/) | Classification | colour photos of ten classes: scaling each colour, overfitting, where Dense layers reach their limit |
| [shapes/](shapes/) | Classification | circles, squares, triangles and crosses that the tutorial draws itself, so it needs no download |
| [denoising/](denoising/) | Regression | removing noise with a small network slid over the image, new noise in every epoch, PSNR, a blur to beat |

Run one with `npm run build`, then `node examples/image/<task>/main.mjs`.

A Dense layer has a weight for every pixel, so it must learn a shape at every place in the image. Convolution layers, which are planned, look for the same pattern everywhere. The denoising tutorial does this by hand: it applies one small network to every patch of the image.
