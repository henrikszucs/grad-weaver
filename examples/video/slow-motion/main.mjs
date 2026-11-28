// Slow motion: a network makes up the frame between two frames of a video (frame
// interpolation), so that a clip can be played at half speed without stuttering. Each pixel of
// the made-up frame is a number to get right, which makes this regression. Also shows a small
// network slid over a frame, built by hand (it computes what convolution layers do), and two
// simple methods for it to beat.
//
// Run it:  npm run build && node examples/video/slow-motion/main.mjs
//
// The frames are drawn here, from a seed, so the tutorial needs no files.

import gw from "gradweaver";

const SIZE = 10;
const PIXELS = SIZE * SIZE;
// The network looks at PATCH x PATCH pixels of both frames to make the pixel in the middle.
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
const random = randomNumbers(11);

// A frame with a soft ball whose centre is at (x, y), which need not be a whole pixel. The
// values go from 0 (black) to 1 (white), row by row.
function drawFrame(x, y) {
    const pixels = new Float32Array(PIXELS);
    for (let row = 0; row < SIZE; row++) {
        for (let column = 0; column < SIZE; column++) {
            pixels[row * SIZE + column] = Math.exp(-((column - x) ** 2 + (row - y) ** 2) / 2);
        }
    }
    return pixels;
}

// Three frames in a row of a ball that moves in a straight line: the frame before, the one in
// between, and the one after. Speed and direction are random; the ball may be partly outside.
function makeTriple() {
    const x = random() * (SIZE + 2) - 1;
    const y = random() * (SIZE + 2) - 1;
    const angle = random() * 2 * Math.PI;
    // Pixels per frame of the slow-motion clip, so twice as many between the frames given.
    const speed = 0.5 + random();
    const dx = speed * Math.cos(angle);
    const dy = speed * Math.sin(angle);
    return { "before": drawFrame(x - dx, y - dy), "between": drawFrame(x, y), "after": drawFrame(x + dx, y + dy) };
}

// The PATCH x PATCH pixels around (x, y) of each frame, frame by frame and row by row. Pixels
// outside the frame count as black.
function patchesAt(frames, x, y) {
    const patches = new Float32Array(frames.length * PATCH * PATCH);
    frames.forEach((pixels, frame) => {
        for (let dy = -HALF; dy <= HALF; dy++) {
            for (let dx = -HALF; dx <= HALF; dx++) {
                if (x + dx >= 0 && x + dx < SIZE && y + dy >= 0 && y + dy < SIZE) {
                    patches[(frame * PATCH + dy + HALF) * PATCH + dx + HALF] = pixels[(y + dy) * SIZE + x + dx];
                }
            }
        }
    });
    return patches;
}

// A sample is the same patch of the frame before and the frame after, [2, PATCH, PATCH], and
// the answer is the pixel in its middle in the frame between.
function makeDataset(triples, positions, options) {
    const dataset = new gw.data.Dataset(async ({ triple, x, y }) => ({
        "x": new gw.data.Tensor(patchesAt([triples[triple].before, triples[triple].after], x, y), [2, PATCH, PATCH]),
        "y": new gw.data.Tensor([triples[triple].between[y * SIZE + x]], [1])
    }), options);
    dataset.add(...positions);
    return dataset;
}

// Training: patches at random places in 2000 triples.
const trainTriples = Array.from({ "length": 2000 }, makeTriple);
const training = makeDataset(trainTriples, Array.from({ "length": 20000 }, () => ({
    "triple": Math.floor(random() * trainTriples.length),
    "x": Math.floor(random() * SIZE),
    "y": Math.floor(random() * SIZE)
})), { "batch": 64, "shuffle": true });

// Testing: every pixel of 30 new triples once, so that the PSNR of the dataset is that of the
// made-up frames.
const testTriples = Array.from({ "length": 30 }, makeTriple);
const everyPixel = [];
testTriples.forEach((_, triple) => {
    for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
            everyPixel.push({ triple, x, y });
        }
    }
});
const test = makeDataset(testTriples, everyPixel, { "batch": 256 });

// --- Two results to beat --------------------------------------------------------------------

// PSNR in decibels, from the mean squared error over all pixels: higher is better.
function psnr(made) {
    let squaredError = 0;
    made.forEach((pixels, triple) => {
        pixels.forEach((value, index) => {
            squaredError += (value - testTriples[triple].between[index]) ** 2;
        });
    });
    return 10 * Math.log10(1 / (squaredError / (made.length * PIXELS)));
}

// Showing the frame before again, which is what a video player does when it plays slowly.
const repeated = testTriples.map(({ before }) => before);
// The average of the two frames: two faint balls instead of one ball in the middle.
const averaged = testTriples.map(({ before, after }) => before.map((value, index) => (value + after[index]) / 2));
console.log(`Repeating a frame:     ${psnr(repeated).toFixed(1)} dB`);
console.log(`Averaging two frames:  ${psnr(averaged).toFixed(1)} dB`);

// --- The network ----------------------------------------------------------------------------

// It sees one place in both frames at a time, so it only has to learn how a moving edge looks
// before and after, which is the same everywhere in the frame.
//
// Applied to every place, this network computes exactly what a Conv2D layer with a 5 x 5 kernel
// and 32 filters, followed by two 1 x 1 convolutions (32 filters, then 1), computes over the
// two frames given as the two channels of one image, with "same" padding. It is built by hand
// here to show the idea, and to stay fast on a CPU: it trains on patches at random places, not
// on every pixel of every frame.
const input = new gw.layers.Input({ "shape": [2, PATCH, PATCH] });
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
    "epochs": 8,
    "validationData": test,
    "callbacks": {
        "onEpochEnd": (epoch, logs) => {
            console.log(`epoch ${epoch + 1}: loss ${logs.losses.train[0].toFixed(5)}, made-up test frames ${logs.metrics.val[0].toFixed(1)} dB`);
        }
    }
});

// --- Make up a whole frame ------------------------------------------------------------------

// One patch per pixel, in one batch: [PIXELS, 2, PATCH, PATCH]. The answers, in order, are the
// frame between.
async function frameBetween(before, after) {
    const patches = new Float32Array(PIXELS * 2 * PATCH * PATCH);
    for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
            patches.set(patchesAt([before, after], x, y), (y * SIZE + x) * 2 * PATCH * PATCH);
        }
    }
    using batch = new gw.data.Tensor(patches, [PIXELS, 2, PATCH, PATCH]);
    using output = await model.predict(batch);
    return output.data();
}

// A ball that crosses the middle of the frame. A whole clip is done the same way, pair by pair:
// N frames become 2N - 1.
const before = drawFrame(3.4, 3.2);
const after = drawFrame(6.2, 5.0);
const frames = [
    { "name": "frame 1", "pixels": before },
    { "name": "average", "pixels": before.map((value, index) => (value + after[index]) / 2) },
    { "name": "network", "pixels": await frameBetween(before, after) },
    { "name": "true frame 1.5", "pixels": drawFrame(4.8, 4.1) },
    { "name": "frame 2", "pixels": after }
];

// Frames as text, side by side: darker characters for darker pixels, two per pixel so that the
// ball stays round.
const SHADES = " .:-=+*#%@";
const shade = (value) => SHADES[Math.min(SHADES.length - 1, Math.max(0, Math.floor(value * SHADES.length)))].repeat(2);
console.log("");
for (let y = 0; y < SIZE; y++) {
    console.log(frames.map(({ pixels }) => Array.from(pixels.subarray(y * SIZE, (y + 1) * SIZE), shade).join("")).join("  "));
}
console.log(frames.map(({ name }) => name.padEnd(SIZE * 2)).join("  "));

await model.dispose();
