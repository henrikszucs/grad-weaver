// Image denoising: a network learns to remove noise from images. Each pixel it gives back is a
// number to get as close as possible to the clean image's, which makes this regression: the
// loss is the mean squared error, and the results are measured in PSNR, the usual measure of
// image quality. Also shows a small network slid over an image, built by hand (it computes
// what convolution layers do), new random noise in every epoch, and how to check that a network
// beats a simple method.
//
// Run it:  npm run build && node examples/image/denoising/main.mjs
//
// The images are drawn here, from a seed, so the tutorial needs no files.

import gw from "gradweaver";

const SIZE = 16;
const PIXELS = SIZE * SIZE;
// The noise: normally distributed, with this standard deviation.
const NOISE = 0.25;
// The network looks at PATCH x PATCH pixels to clean the one in the middle.
const PATCH = 5;
const HALF = (PATCH - 1) / 2;

// --- The data -------------------------------------------------------------------------------

// Random numbers from a seed (the mulberry32 generator), so that every run is the same.
function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
const random = randomNumbers(5);

// A normally distributed random number (the Box-Muller method).
function gaussian() {
    return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}

// A clean image: one to three rectangles and discs of random brightness on black. The values
// go from 0 (black) to 1 (white), row by row.
function drawImage() {
    const pixels = new Float32Array(PIXELS);
    const count = 1 + Math.floor(random() * 3);
    for (let shape = 0; shape < count; shape++) {
        const brightness = 0.4 + random() * 0.6;
        const centreX = random() * SIZE;
        const centreY = random() * SIZE;
        const radius = 2 + random() * 4;
        const disc = random() < 0.5;
        for (let y = 0; y < SIZE; y++) {
            for (let x = 0; x < SIZE; x++) {
                const dx = x - centreX;
                const dy = y - centreY;
                if (disc ? dx * dx + dy * dy <= radius * radius : Math.abs(dx) <= radius && Math.abs(dy) <= radius * 0.6) {
                    pixels[y * SIZE + x] = brightness;
                }
            }
        }
    }
    return pixels;
}

// The image with noise, kept between 0 and 1 like the pixels of a real image.
function addNoise(pixels) {
    return pixels.map((value) => Math.min(1, Math.max(0, value + gaussian() * NOISE)));
}

// The PATCH x PATCH pixels around (x, y), row by row. Pixels outside the image count as black.
function patchAt(pixels, x, y) {
    const patch = new Float32Array(PATCH * PATCH);
    for (let dy = -HALF; dy <= HALF; dy++) {
        for (let dx = -HALF; dx <= HALF; dx++) {
            if (x + dx >= 0 && x + dx < SIZE && y + dy >= 0 && y + dy < SIZE) {
                patch[(dy + HALF) * PATCH + dx + HALF] = pixels[(y + dy) * SIZE + x + dx];
            }
        }
    }
    return patch;
}

// A sample is one noisy patch, and the answer is the clean pixel in its middle.
//
// Training: the loader adds the noise, and a dataset keeps no samples by default (see the
// "cacheMemory" option), so every epoch puts new noise on the same images. The network
// cannot learn the noise by heart, only how to remove it.
const trainImages = Array.from({ "length": 2000 }, drawImage);
const training = new gw.data.Dataset(async ({ image, x, y }) => ({
    "x": new gw.data.Tensor(patchAt(addNoise(trainImages[image]), x, y), [PATCH, PATCH]),
    "y": new gw.data.Tensor([trainImages[image][y * SIZE + x]], [1])
}), { "batch": 64, "shuffle": true });
for (let i = 0; i < 20000; i++) {
    training.add({ "image": Math.floor(random() * trainImages.length), "x": Math.floor(random() * SIZE), "y": Math.floor(random() * SIZE) });
}

// Testing: new images, whose noise stays the same so that results can be compared. The
// dataset has every pixel of every test image once, so its PSNR is that of the cleaned images.
const testImages = Array.from({ "length": 50 }, () => {
    const clean = drawImage();
    return { clean, "noisy": addNoise(clean) };
});
const test = new gw.data.Dataset(async ({ image, x, y }) => ({
    "x": new gw.data.Tensor(patchAt(testImages[image].noisy, x, y), [PATCH, PATCH]),
    "y": new gw.data.Tensor([testImages[image].clean[y * SIZE + x]], [1])
}), { "batch": 256 });
testImages.forEach((_, image) => {
    for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
            test.add({ image, x, y });
        }
    }
});

// --- Two results to beat --------------------------------------------------------------------

// PSNR in decibels, from the mean squared error over all pixels: higher is better, and every
// 3 dB more halves the error.
function psnr(images, cleanImages) {
    let squaredError = 0;
    images.forEach((pixels, image) => {
        pixels.forEach((value, index) => {
            squaredError += (value - cleanImages[image][index]) ** 2;
        });
    });
    return 10 * Math.log10(1 / (squaredError / (images.length * PIXELS)));
}

// A simple method without learning: each pixel becomes the average of its 3 x 3 neighbourhood.
// It removes noise, but blurs the edges too.
function blur(pixels) {
    const result = new Float32Array(PIXELS);
    for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
            let sum = 0;
            let count = 0;
            for (let ny = Math.max(0, y - 1); ny <= Math.min(SIZE - 1, y + 1); ny++) {
                for (let nx = Math.max(0, x - 1); nx <= Math.min(SIZE - 1, x + 1); nx++) {
                    sum += pixels[ny * SIZE + nx];
                    count++;
                }
            }
            result[y * SIZE + x] = sum / count;
        }
    }
    return result;
}

const cleanImages = testImages.map(({ clean }) => clean);
console.log(`Noisy images:   ${psnr(testImages.map(({ noisy }) => noisy), cleanImages).toFixed(1)} dB`);
console.log(`Blurred images: ${psnr(testImages.map(({ noisy }) => blur(noisy)), cleanImages).toFixed(1)} dB`);

// --- The network ----------------------------------------------------------------------------

// Small, because it sees one patch at a time. It learns which differences between neighbours
// are noise and which are edges, which a blur cannot tell apart.
//
// Applied to every patch, this network computes exactly what a Conv2D layer with a 5 x 5 kernel
// and 32 filters, followed by two 1 x 1 convolutions (32 filters, then 1), computes over the
// whole image with "same" padding. It is built by hand here to show the idea, and to stay fast
// on a CPU: it trains on patches at random places, not on every pixel of every image.
const input = new gw.layers.Input({ "shape": [PATCH, PATCH] });
const flat = new gw.layers.Flatten().connect(input);
const first = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(flat);
const second = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(first);
const pixel = new gw.layers.Dense({ "units": 1 }).connect(second);

const model = await gw.model.create({
    "inputs": [input],
    "outputs": [pixel],
    "losses": [new gw.losses.MeanSquaredError()],
    "metrics": [new gw.metrics.PSNR()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.002 })
});

// --- Train ----------------------------------------------------------------------------------

await model.fit(training, {
    "epochs": 6,
    "validationData": test,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(4)}, cleaned test images ${logs.metrics.val[0].toFixed(1)} dB`);
        }
    }
});

// --- Clean a whole image --------------------------------------------------------------------

// The network cleans one pixel per patch, so a whole image is a batch of one patch per pixel:
// [PIXELS, PATCH, PATCH]. The answers, in order, are the cleaned image.
async function denoise(noisy) {
    const patches = new Float32Array(PIXELS * PATCH * PATCH);
    for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
            patches.set(patchAt(noisy, x, y), (y * SIZE + x) * PATCH * PATCH);
        }
    }
    using batch = new gw.data.Tensor(patches, [PIXELS, PATCH, PATCH]);
    using output = await model.predict(batch);
    return output.data();
}

// A test image with two shapes: the edges show the difference between blurring and cleaning.
const example = testImages[1];
const images = [
    { "name": "noisy", "pixels": example.noisy },
    { "name": "blurred", "pixels": blur(example.noisy) },
    { "name": "network", "pixels": await denoise(example.noisy) },
    { "name": "clean", "pixels": example.clean }
];

// Images as text, side by side: darker characters for darker pixels, two per pixel so that
// the shapes keep their proportions.
const SHADES = " .:-=+*#%@";
const shade = (value) => SHADES[Math.min(SHADES.length - 1, Math.max(0, Math.floor(value * SHADES.length)))].repeat(2);
console.log("");
for (let y = 0; y < SIZE; y++) {
    console.log(images.map(({ pixels }) => Array.from(pixels.subarray(y * SIZE, (y + 1) * SIZE), shade).join("")).join("  "));
}
console.log(images.map(({ name }) => name.padEnd(SIZE * 2)).join("  "));

await model.dispose();
