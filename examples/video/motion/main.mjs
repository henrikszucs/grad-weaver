// Video classification: which way does the square move? A clip is a few frames, so its input
// has one dimension more than an image: time. The tutorial trains the same network three
// times, on 1, 2 and 4 frames of each clip, to show why a video model needs several frames;
// then a network made for clips, of 3-D convolutions, which slide over the frames as well as
// across them, and global max pooling, which finds a movement wherever it is.
//
// Run it:  node examples/video/motion/main.mjs
//
// The clips are drawn here, from a seed, so the tutorial needs no files. For a video of your
// own, the loader would decode a few frames into the same kind of Float32Array.

import gw from "gradweaver";

const SIZE = 12;
const FRAMES = 4;
// The side of the moving square, in pixels.
const OBJECT = 3;
// The classes: how far the square moves per frame, across (dx) and down (dy).
const DIRECTIONS = [
    { "name": "left", "dx": -1, "dy": 0 },
    { "name": "right", "dx": 1, "dy": 0 },
    { "name": "up", "dx": 0, "dy": -1 },
    { "name": "down", "dx": 0, "dy": 1 },
    { "name": "still", "dx": 0, "dy": 0 }
];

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
const random = randomNumbers(2);

// One clip: a square that starts at a random place and moves one pixel per frame in the
// direction of its class, on a noisy background. The values go frame by frame, then row by row.
function makeClip(label) {
    const { dx, dy } = DIRECTIONS[label];
    const travel = FRAMES - 1;
    // Starts where the square stays inside the frame all the time.
    const startX = (dx < 0 ? travel : 0) + Math.floor(random() * (SIZE - OBJECT - Math.abs(dx) * travel + 1));
    const startY = (dy < 0 ? travel : 0) + Math.floor(random() * (SIZE - OBJECT - Math.abs(dy) * travel + 1));
    const brightness = 0.6 + random() * 0.4;
    const pixels = new Float32Array(FRAMES * SIZE * SIZE);
    for (let frame = 0; frame < FRAMES; frame++) {
        for (let y = 0; y < SIZE; y++) {
            for (let x = 0; x < SIZE; x++) {
                const across = x - (startX + dx * frame);
                const down = y - (startY + dy * frame);
                const inside = across >= 0 && across < OBJECT && down >= 0 && down < OBJECT;
                pixels[(frame * SIZE + y) * SIZE + x] = Math.min(1, (inside ? brightness : 0) + random() * 0.2);
            }
        }
    }
    return { pixels, label };
}

function makeClips(perClass) {
    const clips = [];
    for (let i = 0; i < perClass; i++) {
        for (let label = 0; label < DIRECTIONS.length; label++) {
            clips.push(makeClip(label));
        }
    }
    return clips;
}

const training = makeClips(400);
// New clips, kept apart to measure the network on.
const test = makeClips(100);

// A sample is the last `frameCount` frames of a clip, [frameCount, SIZE, SIZE], and the
// direction one-hot: [0, 0, 0, 1, 0] is "down".
function makeDataset(clips, frameCount) {
    const dataset = new gw.data.Dataset(async ({ pixels, label }) => ({
        "x": new gw.data.Tensor(pixels.slice((FRAMES - frameCount) * SIZE * SIZE), [frameCount, SIZE, SIZE]),
        "y": new gw.data.Tensor(DIRECTIONS.map((_, index) => (index === label ? 1 : 0)), [DIRECTIONS.length])
    }), { "batch": 32, "shuffle": true });
    dataset.add(...clips);
    return dataset;
}

// --- The networks ---------------------------------------------------------------------------

// The frames are flattened into one row of numbers, like the rows of an image. Time is just
// another dimension of the input; the network learns which pixels to compare across frames.
// It has 4 · 144 · 64 + 64 + 64 · 5 + 5 = 37,253 weights for 4 frames: one for every pixel of
// every frame, so a square moving left in a corner and one moving left in the middle are
// different patterns to it, each learned on its own.
function dense(input) {
    const flat = new gw.layers.Flatten().connect(input);
    const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu" }).connect(flat);
    return new gw.layers.Dense({ "units": DIRECTIONS.length }).connect(hidden);
}

// A 3-D convolution slides a small kernel over the frames as well as across them: [2, 3, 3]
// looks at 3 x 3 pixels of two frames, one after the other, which is enough to see a move of
// one pixel, and the same weights look everywhere, so a movement is learned once for every
// place. The clip of every frame, [frames, height, width], gets a channel, as images have:
// [frames, height, width, 1]. The second convolution looks at more frames and a wider area, in
// steps of two pixels. Where the square moves does not matter, only which way: global max
// pooling keeps the strongest response of each of the 16 kernels anywhere in the clip, and the
// last layer reads those 16 numbers. 152 + 2,320 + 85 = 2,557 weights in all, fourteen times
// fewer than the dense network's.
function convolutional(input) {
    const volume = new gw.layers.Reshape({ "targetShape": [FRAMES, SIZE, SIZE, 1] }).connect(input);
    const moves = new gw.layers.Conv3D({ "filters": 8, "kernelSize": [2, 3, 3], "activation": "relu" }).connect(volume);
    const wider = new gw.layers.Conv3D({ "filters": 16, "kernelSize": [2, 3, 3], "strides": [1, 2, 2], "activation": "relu" }).connect(moves);
    const strongest = new gw.layers.GlobalMaxPooling3D().connect(wider);
    return new gw.layers.Dense({ "units": DIRECTIONS.length }).connect(strongest);
}

// --- Training ---------------------------------------------------------------------------------

async function train(frameCount, network = dense) {
    const input = new gw.layers.Input({ "shape": [frameCount, SIZE, SIZE] });
    const scores = network(input);

    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.CategoricalAccuracy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.002 })
    });
    await model.fit(makeDataset(training, frameCount), { "epochs": 6 });
    const result = await model.evaluate(makeDataset(test, frameCount));
    return { model, "accuracy": result.metrics[0] };
}

// One frame shows where the square is, not where it goes: that network can only guess. Two
// frames show the movement.
const report = (label, accuracy) => console.log(`${label.padEnd(26)}${(accuracy * 100).toFixed(1)}%`);
console.log("Network, frames it sees   share of new clips it gets right");
for (const frameCount of [1, 2, FRAMES]) {
    const { model, accuracy } = await train(frameCount);
    report(`dense, ${frameCount}`, accuracy);
    await model.dispose();
}
// The convolutional network sees every frame, and is kept, to look at one clip with it.
const { model, accuracy } = await train(FRAMES, convolutional);
report(`Conv3D, ${FRAMES}`, accuracy);

// --- Look at one clip -----------------------------------------------------------------------

const [clip] = test.filter(({ label }) => DIRECTIONS[label].name === "up");
let scores;
{
    using batch = new gw.data.Tensor(clip.pixels, [1, FRAMES, SIZE, SIZE]);
    using output = await model.predict(batch);
    scores = Array.from(await output.data());
}
// Softmax, on the host: the scores as probabilities.
const largest = Math.max(...scores);
const exps = scores.map((score) => Math.exp(score - largest));
const answer = scores.indexOf(largest);

// The frames as text, side by side: darker characters for darker pixels, two per pixel so that
// the square stays square.
const SHADES = " .:-=+*#%@";
const shade = (value) => SHADES[Math.min(SHADES.length - 1, Math.floor(value * SHADES.length))].repeat(2);
console.log("");
for (let y = 0; y < SIZE; y++) {
    const rows = [];
    for (let frame = 0; frame < FRAMES; frame++) {
        const start = (frame * SIZE + y) * SIZE;
        rows.push(Array.from(clip.pixels.subarray(start, start + SIZE), shade).join(""));
    }
    console.log(rows.join("   "));
}
console.log(Array.from({ "length": FRAMES }, (_, frame) => `frame ${frame + 1}`.padEnd(SIZE * 2)).join("   "));
console.log(`\nThe square moves ${DIRECTIONS[clip.label].name}; the network says "${DIRECTIONS[answer].name}", ${(exps[answer] / exps.reduce((a, b) => a + b, 0) * 100).toFixed(1)}% sure.`);

await model.dispose();
