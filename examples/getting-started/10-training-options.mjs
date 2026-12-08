// Training choices: the same small network, trained on the same data with different optimizers,
// learning rates, losses and starting weights, to see what each choice does. The network tells
// which of three spiral arms a point lies on (as examples/classification/spirals/ does).
//
// Run it:  node examples/getting-started/10-training-options.mjs
//
// Every run starts from the same weights (the initializers draw from seeds) and sees the batches
// in the same order, so the numbers it prints are the same each time: what differs between the
// lines is only the choice being tried.

import gw from "gradweaver";

const CLASSES = 3;
const EPOCHS = 40;
const BATCH = 32;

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
const random = randomNumbers(3);

// Points on three arms that wind around the centre, a little off the arm.
function makePoints(perClass) {
    const points = [];
    for (let label = 0; label < CLASSES; label++) {
        for (let i = 0; i < perClass; i++) {
            const t = random();
            const angle = (label / CLASSES + t * 1.25) * 2 * Math.PI;
            const radius = 0.15 + 0.8 * t;
            const point = [radius * Math.cos(angle) + (random() - 0.5) * 0.15, radius * Math.sin(angle) + (random() - 0.5) * 0.15];
            points.push({ point, label });
        }
    }
    return points;
}

const training = makePoints(300);
const test = makePoints(100);

// A dataset of one-hot targets, shuffled from a seed: every run sees the batches in one order.
function makeDataset(points) {
    const dataset = new gw.data.Dataset(async ({ point, label }) => ({
        "x": new gw.data.Tensor(point, [2]),
        "y": new gw.data.Tensor(Array.from({ "length": CLASSES }, (_, index) => (index === label ? 1 : 0)), [CLASSES])
    }), { "batch": BATCH, "shuffle": true, "seed": 1 });
    dataset.add(...points);
    return dataset;
}

// The steps of the whole training: a learning-rate schedule is counted in steps (batches).
const STEPS = EPOCHS * Math.ceil(training.length / BATCH);

// --- One way of training --------------------------------------------------------------------

/**
 * Builds the network with the given starting weights, trains it with the given optimizer and
 * loss, and returns its loss and accuracy on points it has not seen.
 * @param {object} choices
 * @param {import("gradweaver").optimizers.Optimizer} choices.optimizer
 * @param {import("gradweaver").losses.Loss} [choices.loss] SoftmaxCrossEntropy if none
 * @param {new (options: { seed: number }) => import("gradweaver").initializers.Initializer} [choices.initializer] the class of the starting weights; the layers' default if none
 * @param {string} [choices.activation] of the two hidden layers; relu if none
 */
async function train({ optimizer, loss = new gw.losses.SoftmaxCrossEntropy(), initializer, activation = "relu" }) {
    // Each layer's starting weights: the initializer given, or the layer's default (HeNormal).
    const kernel = (seed) => (initializer ? { "kernelInitializer": new initializer({ seed }) } : {});
    const input = new gw.layers.Input({ "shape": [2] });
    const first = new gw.layers.Dense({ "units": 32, activation, ...kernel(1) }).connect(input);
    const second = new gw.layers.Dense({ "units": 32, activation, ...kernel(2) }).connect(first);
    const scores = new gw.layers.Dense({ "units": CLASSES, ...kernel(3) }).connect(second);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [loss],
        optimizer
    });
    await model.fit(makeDataset(training), { "epochs": EPOCHS });
    const result = await measured(model);
    model.dispose();
    return result;
}

// The loss and accuracy on the test points, worked out here from the scores, so that every line
// is measured alike (a model's own evaluate() would use its own loss, label smoothing and all):
// the cross-entropy, -log of the probability softmax gives the true class, and the share of
// points whose true class has the highest score.
async function measured(model) {
    using batch = new gw.data.Tensor(test.flatMap(({ point }) => point), [test.length, 2]);
    using result = await model.predict(batch);
    const scores = await result.data();
    let loss = 0;
    let right = 0;
    test.forEach(({ label }, row) => {
        const own = Array.from(scores.subarray(row * CLASSES, (row + 1) * CLASSES));
        const largest = Math.max(...own);
        const total = own.reduce((sum, score) => sum + Math.exp(score - largest), 0);
        loss += Math.log(total) - (own[label] - largest);
        right += own[label] === largest ? 1 : 0;
    });
    return { "loss": loss / test.length, "accuracy": right / test.length };
}

function report(name, { loss, accuracy }) {
    console.log(`${name.padEnd(46)} loss ${loss.toFixed(3)}, accuracy ${(accuracy * 100).toFixed(1)}%`);
}

// --- The choices ----------------------------------------------------------------------------

console.log(`Three spirals, ${EPOCHS} epochs, the same starting weights for each line:\n`);

// Adam: the usual first choice. Each weight gets a step size of its own, from averages of its
// past gradients, so one learning rate suits most networks.
report("Adam, learning rate 0.01", await train({ "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) }));

// Plain SGD moves each weight against its gradient, times the learning rate. With momentum it
// keeps going the way it has been going (a running average of its steps), which carries it
// through flat stretches. Its steps then grow to about 1 / (1 - momentum) times the learning
// rate, ten times with 0.9, so it wants a smaller one: at 0.1 it overshoots.
report("SGD, learning rate 0.1", await train({ "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }) }));
report("SGD with momentum 0.9, learning rate 0.1", await train({ "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1, "momentum": 0.9 }) }));
report("SGD with momentum 0.9, learning rate 0.03", await train({ "optimizer": new gw.optimizers.SGD({ "learningRate": 0.03, "momentum": 0.9 }) }));

// A learning-rate schedule changes the rate as training goes. CosineDecay lowers it along half a
// cosine: large steps first, which find the right region, then small ones, which settle in it,
// so momentum can start from 0.1 after all. A schedule is saved with the model, so a checkpoint
// resumes it where it was.
const cosine = new gw.optimizers.schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": STEPS });
report("SGD with momentum, a cosine schedule from 0.1", await train({ "optimizer": new gw.optimizers.SGD({ "learningRate": cosine, "momentum": 0.9, "nesterov": true }) }));

// Weight decay pulls every weight a little towards 0 at each step, which keeps a network from
// leaning on a few large weights. AdamW is Adam with it; every optimizer takes `weightDecay`.
// Label smoothing aims the scores at 0.9 for the true class rather than 1, so the network does
// not grow ever more sure of itself.
report("AdamW, and label smoothing 0.1", await train({
    "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01, "weightDecay": 0.01 }),
    "loss": new gw.losses.SoftmaxCrossEntropy({ "labelSmoothing": 0.1 })
}));

// Lion steps by the sign of its averaged gradient, so every weight moves by the learning rate
// itself: it wants a learning rate several times smaller than Adam's.
report("Lion, learning rate 0.002", await train({ "optimizer": new gw.optimizers.Lion({ "learningRate": 0.002 }) }));

// Starting weights. How far they spread decides how a network starts: tanh is nearly a straight
// line for small values, so a tanh network whose weights start small starts nearly linear, and
// three spirals are not told apart by straight lines. Here the first layer has 2 inputs and 32
// outputs. GlorotNormal divides by the average of the two, 17, and starts it small (deviation
// 0.24): in 40 epochs the network gets little past guessing. LecunNormal divides by the inputs
// alone (0.71), and HeNormal, Dense's default, by half of them (1): each starts more of tanh's
// curve working. No initializer is best for every network; the defaults suit the usual ones.
const adam = () => new gw.optimizers.Adam({ "learningRate": 0.01 });
report("tanh, starting GlorotNormal", await train({ "optimizer": adam(), "activation": "tanh", "initializer": gw.initializers.GlorotNormal }));
report("tanh, starting LecunNormal", await train({ "optimizer": adam(), "activation": "tanh", "initializer": gw.initializers.LecunNormal }));
report("tanh, starting HeNormal (Dense's default)", await train({ "optimizer": adam(), "activation": "tanh" }));
