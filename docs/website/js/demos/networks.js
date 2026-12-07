// The demos' networks, made with a GradWeaver object passed in: the page's copy of the library
// (lib/gradweaver.mjs) and the Node.js scripts that train the shipped weights
// (src/website/demos/) build them alike, so that the weights fit the page's own models.

export const SIZE = 28;
export const PIXELS = SIZE * SIZE;
export const CLASSES = 10;
// The kind the diffusion network is told when it is not told one: it learned to make any.
export const ANY_KIND = CLASSES;

/**
 * The classifier of the MNIST and Fashion-MNIST demos: two convolutions, each followed by max
 * pooling (28 x 28, then 14 x 14, then 7 x 7), and two Dense layers. It takes images
 * [28, 28, 1] of pixels from 0 to 1, and gives a score per class.
 */
export function createClassifier(gw, resources) {
    const input = new gw.layers.Input({ "shape": [SIZE, SIZE, 1] });
    const strokes = new gw.layers.Conv2D({ "name": "strokes", "filters": 16, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
    const smaller = new gw.layers.MaxPooling2D().connect(strokes);
    const shapes = new gw.layers.Conv2D({ "name": "shapes", "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(smaller);
    const smallest = new gw.layers.MaxPooling2D().connect(shapes);
    const flat = new gw.layers.Flatten().connect(smallest);
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 64, "activation": "relu" }).connect(flat);
    const scores = new gw.layers.Dense({ "name": "scores", "units": CLASSES }).connect(hidden);
    return gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.SparseCategoricalAccuracy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.002 }),
        resources
    });
}

/**
 * A dataset of images and their classes, from a part of MNIST or Fashion-MNIST (`images`: bytes,
 * 784 an image; `labels`: a class each): the first `count`, scaled from 0 to 1, in batches of 64.
 */
export function classifiedImages(gw, part, count, options = {}) {
    const samples = new gw.data.Dataset(async (index) => {
        const pixels = Float32Array.from(part.images.subarray(index * PIXELS, (index + 1) * PIXELS), (value) => value / 255);
        return { "x": new gw.data.Tensor(pixels, [SIZE, SIZE, 1]), "y": new gw.data.Tensor(new Int32Array([part.labels[index]]), []) };
    }, { "batch": 64, ...options });
    samples.add(...Array.from({ "length": count }, (_, index) => index));
    return samples;
}

// The layers of the diffusion network that GradWeaver does not have built in, written with the
// op builder.
function diffusionLayers(gw) {
    // The step of the noise, t from 0 to 1, as sines and cosines of 16 frequencies: [batch, 32].
    class StepEmbedding extends gw.layers.Layer {
        call([t], ops) {
            const frequencies = Float32Array.from({ "length": 16 }, (_, i) => 1000 * Math.exp(-Math.log(1000) * i / 16));
            const angles = ops.mul(t, ops.constant(frequencies, [16]));
            return ops.concat([ops.sin(angles), ops.cos(angles)], -1);
        }
    }

    // Adds a vector per sample, [batch, channels], to every pixel of an image of features.
    class AddToPixels extends gw.layers.Layer {
        call([image, vector], ops) {
            return ops.add(image, ops.reshape(vector, [vector.shape[0], 1, 1, vector.shape[1]]));
        }
    }

    // Doubles the height and width: each pixel becomes 2 x 2 equal ones.
    class Upsample extends gw.layers.Layer {
        call([x], ops) {
            const [batch, height, width, channels] = x.shape;
            const wide = ops.reshape(x, [batch, height, width, 1, channels]);
            const twice = ops.reshape(ops.concat([wide, wide], 3), [batch, height, 1, 2 * width, channels]);
            return ops.reshape(ops.concat([twice, twice], 2), [batch, 2 * height, 2 * width, channels]);
        }
    }

    // An image of features as a sequence of its pixels, [batch, height * width, channels], for
    // attention; and back, given an image of the shape to return to.
    class ToPixels extends gw.layers.Layer {
        call([x], ops) {
            const [batch, height, width, channels] = x.shape;
            return ops.reshape(x, [batch, height * width, channels]);
        }
    }

    class ToImage extends gw.layers.Layer {
        call([sequence, like], ops) {
            return ops.reshape(sequence, like.shape);
        }
    }

    return { StepEmbedding, AddToPixels, Upsample, ToPixels, ToImage };
}

/**
 * The network of the diffusion demo: a small U-Net. It takes a noisy image [28, 28, 1] (pixels
 * from -1 to 1 under noise), its step t [1] (from 0, no noise, to 1, only noise) and the kind
 * of clothing to make [1] (a class of Fashion-MNIST, or ANY_KIND), and estimates the noise in
 * the image. Convolutions with strides of 2 go down to 14 x 14 and 7 x 7, where every pixel
 * looks at every other through attention, so that the picture is one piece of clothing;
 * Upsample goes up again, and each level gets the features of its way down as well.
 */
export function createDenoiser(gw, resources) {
    const { StepEmbedding, AddToPixels, Upsample, ToPixels, ToImage } = diffusionLayers(gw);
    const conv = (filters, x, options = {}) => new gw.layers.Conv2D({ filters, "kernelSize": 3, "padding": "same", "activation": "silu", ...options }).connect(x);
    const image = new gw.layers.Input({ "shape": [SIZE, SIZE, 1] });
    const step = new gw.layers.Input({ "shape": [1] });
    const kind = new gw.layers.Input({ "shape": [1] });
    // The step and the kind, as one vector that every level gets.
    const stepVector = new gw.layers.Dense({ "units": 64, "activation": "silu" }).connect(new StepEmbedding().connect(step));
    const kindVector = new gw.layers.Flatten().connect(new gw.layers.Embedding({ "inputDim": CLASSES + 1, "outputDim": 64 }).connect(kind));
    const told = new gw.layers.Dense({ "units": 64, "activation": "silu" }).connect(new gw.layers.Add().connect(stepVector, kindVector));
    const withTold = (x, channels) => new AddToPixels().connect(x, new gw.layers.Dense({ "units": channels }).connect(told));
    const level = (channels, x, options) => conv(channels, withTold(conv(channels, x, options), channels));

    const top = level(24, image);
    const middle = level(48, top, { "strides": 2 });
    const bottom = level(96, middle, { "strides": 2 });
    const pixels = new gw.layers.LayerNormalization().connect(new ToPixels().connect(bottom));
    const attended = new gw.layers.MultiHeadAttention({ "heads": 4, "keyDim": 24 }).connect(pixels);
    const whole = conv(96, new gw.layers.Add().connect(bottom, new ToImage().connect(attended, bottom)));
    const up = level(48, new gw.layers.Concatenate().connect(new Upsample().connect(whole), middle));
    const out = level(24, new gw.layers.Concatenate().connect(new Upsample().connect(up), top));
    const noise = new gw.layers.Conv2D({ "filters": 1, "kernelSize": 3, "padding": "same" }).connect(out);
    return gw.model.create({
        "inputs": [image, step, kind],
        "outputs": [noise],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
        resources
    });
}
