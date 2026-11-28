// Video classification: which way does the square move? A clip is a few frames, so its input
// has one dimension more than an image: time. The tutorial trains the same network three
// times, on 1, 2 and 4 frames of each clip, to show why a video model needs several frames.
//
// Run it:  npm run build && node examples/video/motion/main.mjs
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

// --- A loss and a metric for classes --------------------------------------------------------

// Softmax cross-entropy: -log(the probability of the true class), written so that it never
// takes the log of 0. See classification/spirals/main.mjs for how it works.
class SoftmaxCrossEntropy extends gw.losses.Loss {
    call(yTrue, yPred, ops) {
        const trueScore = ops.reduceSum(ops.mul(yTrue, yPred), [1], true);
        return ops.log(ops.reduceSum(ops.exp(ops.sub(yPred, trueScore)), [1]));
    }
}

// The share of clips whose true class has the highest score.
class Accuracy extends gw.metrics.Metric {
    build() {
        this.right = this.addVariable("right", []);
        this.seen = this.addVariable("seen", []);
    }

    update(yTrue, yPred, ops) {
        const trueScore = ops.reduceSum(ops.mul(yTrue, yPred), [1], true);
        const higher = ops.reduceSum(ops.cast(ops.greater(yPred, trueScore), "float32"), [1]);
        const right = ops.reduceSum(ops.cast(ops.greater(0.5, higher), "float64"));
        ops.assign(this.right, ops.add(ops.read(this.right), right));
        ops.assign(this.seen, ops.add(ops.read(this.seen), ops.cast(ops.dim(yPred, 0), "float64")));
    }

    result(ops) {
        return ops.div(ops.read(this.right), ops.read(this.seen));
    }
}

// --- The network, trained on 1, 2 and 4 frames ----------------------------------------------

// The frames are flattened into one row of numbers, like the rows of an image. Time is just
// another dimension of the input; the network learns which pixels to compare across frames.
async function train(frameCount) {
    const input = new gw.layers.Input({ "shape": [frameCount, SIZE, SIZE] });
    const flat = new gw.layers.Flatten().connect(input);
    const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu" }).connect(flat);
    const scores = new gw.layers.Dense({ "units": DIRECTIONS.length }).connect(hidden);

    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new SoftmaxCrossEntropy()],
        "metrics": [new Accuracy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.002 })
    });
    await model.fit(makeDataset(training, frameCount), { "epochs": 6 });
    const result = await model.evaluate(makeDataset(test, frameCount));
    return { model, "accuracy": result.metrics[0] };
}

// One frame shows where the square is, not where it goes: that network can only guess. Two
// frames show the movement.
const report = (frameCount, accuracy) => console.log(`${String(frameCount).padStart(6)}                    ${(accuracy * 100).toFixed(1)}%`);
console.log("Frames the network sees   share of new clips it gets right");
for (const frameCount of [1, 2]) {
    const { model, accuracy } = await train(frameCount);
    report(frameCount, accuracy);
    await model.dispose();
}
// The network that sees every frame is kept, to look at one clip with it.
const { model, accuracy } = await train(FRAMES);
report(FRAMES, accuracy);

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
