// Rare faults: a machine's sensors give six readings a second, and about one reading in fifty
// comes from a fault. A network that always answers "no fault" is right 98% of the time and finds
// nothing, so accuracy says little here. Shows what to measure instead (precision, recall, F1 and
// the area under a curve, AUC), how to make the rare class count more in the loss (positiveWeight
// for yes or no, classWeights for several classes), and early stopping that watches one of those
// measures and keeps the weights of its best epoch.
//
// Run it:  node examples/classification/rare-faults/main.mjs
//
// The readings are made up here, from a seed, so every run trains on the same data.

import gw from "gradweaver";

const SENSORS = 6;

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
// A normally distributed number (Box-Muller): mean 0, standard deviation 1.
const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

// The states of the machine, how often each comes, and how it moves the readings: a worn part
// shifts a few of them a little, a broken one more. The readings are noisy, so the states overlap,
// and no network can tell every one apart.
const STATES = [
    { "name": "normal", "share": 0.90, "shift": [0, 0, 0, 0, 0, 0] },
    { "name": "worn", "share": 0.08, "shift": [0.9, 0.6, 0, -0.5, 0, 0] },
    { "name": "broken", "share": 0.02, "shift": [1.8, 0.6, -1.5, 0, 1.0, 0] }
];

// `count` readings: { readings, state }, the states drawn by their shares.
function makeReadings(count) {
    return Array.from({ "length": count }, () => {
        let draw = random();
        const state = STATES.findIndex(({ share }) => (draw -= share) < 0);
        return { "readings": STATES[state].shift.map((shift) => shift + normal()), "state": state === -1 ? 0 : state };
    });
}

const training = makeReadings(6000);
// Readings kept apart: to stop training at the right time, and to measure the network on.
const validation = makeReadings(3000);
const test = makeReadings(3000);
const counts = STATES.map((_, state) => training.filter((sample) => sample.state === state).length);
console.log(`Training readings: ${STATES.map(({ name }, state) => `${counts[state]} ${name}`).join(", ")}`);

// The first question is yes or no: is the machine broken? The target is 1 for "broken", 0 for
// the others. The second, at the end, tells all three states apart.
function makeDataset(samples, target, shuffle = false) {
    const dataset = new gw.data.Dataset(async ({ readings, state }) => ({
        "x": new gw.data.Tensor(readings, [SENSORS]),
        "y": target(state)
    }), { "batch": 64, shuffle, "seed": 1 });
    dataset.add(...samples);
    return dataset;
}
const isBroken = (state) => new gw.data.Tensor([state === 2 ? 1 : 0], [1]);

// --- The network ----------------------------------------------------------------------------

// Six readings in, a score out (above 0 means "broken"), or one score per state.
function network(outputs) {
    const input = new gw.layers.Input({ "shape": [SENSORS] });
    const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 1 }) }).connect(input);
    const more = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 2 }) }).connect(hidden);
    return { input, "output": new gw.layers.Dense({ "units": outputs, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 3 }) }).connect(more) };
}

// What to measure where one answer is rare, all from the answers over a whole epoch:
// - Precision: of the readings the network calls "broken", the share that are.
// - Recall: of the broken readings, the share it finds.
// - F1: the harmonic mean of the two, high only where both are.
// - AUC: the scores ranked rather than cut at 0. The ROC curve's area is the chance that a broken
//   reading scores above a working one: 0.5 is guessing, 1 perfect. The precision-recall curve's
//   says more where "yes" is rare, since it is not lifted by the many easy "no"s.
const yesOrNoMetrics = () => [
    new gw.metrics.BinaryAccuracy({ "name": "accuracy" }),
    new gw.metrics.Precision({ "name": "precision" }),
    new gw.metrics.Recall({ "name": "recall" }),
    new gw.metrics.F1({ "name": "f1" }),
    new gw.metrics.AUC({ "name": "auc" }),
    new gw.metrics.AUC({ "name": "aucPr", "curve": "pr" })
];

// Trains a network for "broken or not" with `loss`, and prints what it measures on the test
// readings. Early stopping watches the precision-recall AUC on the validation readings: training
// stops once it has not risen for 10 epochs, and the network gets back the weights of its best
// epoch (restoreBestWeights, true by default).
async function trainYesOrNo(label, loss) {
    const { input, output } = network(1);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "losses": [loss], "metrics": yesOrNoMetrics(),
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.003 })
    });
    const logs = await model.fit(makeDataset(training, isBroken, true), {
        "epochs": 100,
        "validationData": makeDataset(validation, isBroken),
        "earlyStopping": { "monitor": "aucPr", "mode": "max", "patience": 10 }
    });
    const best = logs.reduce((at, entry, epoch) => (entry.metrics.val[5] > logs[at].metrics.val[5] ? epoch : at), 0);
    const { metrics } = await model.evaluate(makeDataset(test, isBroken));
    const [accuracy, precision, recall, f1, auc, aucPr] = metrics.map((value) => value.toFixed(3));
    console.log(`${label.padEnd(28)} ${String(logs.length).padStart(6)} ${String(best + 1).padStart(5)}  ${accuracy}     ${precision}     ${recall}  ${f1}  ${auc}  ${aucPr}`);
    await model.dispose();
}

// --- Broken or not ---------------------------------------------------------------------------

// The plain loss counts every reading alike: with about 40 working readings to each broken one,
// the network answers "broken" only where it is quite sure. Its accuracy is high, and it finds
// about half of the broken readings (its recall).
//
// positiveWeight makes a "yes" count that many times in the loss. Counting a broken reading as
// much as all the working ones together (their ratio) balances the two answers: the network
// answers "broken" far more readily, finds nearly every broken reading, and pays with many more
// false alarms (lower precision, and accuracy). A weight between the two trades between them. The
// AUCs stay the same: the weight moves where the scores are cut, not how well they rank. So what a
// false alarm costs beside a missed fault decides the weight. (The plain network's scores can also
// be cut lower: Precision, Recall and F1 take a `threshold`.)
const broken = counts[2];
const working = counts[0] + counts[1];
console.log("\nBroken or not, on the test readings:");
console.log("loss                         epochs  best  accuracy  precision  recall  f1     auc    aucPr");
await trainYesOrNo("plain", new gw.losses.BinaryCrossEntropy());
await trainYesOrNo("positiveWeight 5", new gw.losses.BinaryCrossEntropy({ "positiveWeight": 5 }));
await trainYesOrNo(`positiveWeight ${Math.round(working / broken)} (balanced)`, new gw.losses.BinaryCrossEntropy({ "positiveWeight": working / broken }));

// --- All three states ------------------------------------------------------------------------

// With several classes, classWeights gives each class's readings their weight in the loss. Keras's
// "balanced" weights make each class count as much as the others in all: the number of readings
// over (classes × that class's readings). The metrics count by class: recall for each state
// (classId), and F1 averaged over the states alike ("macro"), so that the rare ones count as much
// as "normal". The weights find most worn and broken readings, which the plain loss mostly calls
// normal, at the cost of calling a quarter of the normal ones worn.
const balanced = counts.map((count) => training.length / (STATES.length * count));
const oneHot = (state) => new gw.data.Tensor(STATES.map((_, index) => (index === state ? 1 : 0)), [STATES.length]);
console.log(`\nAll three states, on the test readings (balanced weights: ${balanced.map((weight) => weight.toFixed(2)).join(", ")}):`);
console.log("loss           " + STATES.map(({ name }) => `recall ${name}`.padEnd(15)).join("") + "macro f1");
for (const { label, classWeights } of [{ "label": "plain", "classWeights": undefined }, { "label": "classWeights", "classWeights": balanced }]) {
    const { input, output } = network(STATES.length);
    const metrics = [
        ...STATES.map(({ name }, classId) => new gw.metrics.Recall({ "kind": "categorical", classId, "name": `recall_${name}` })),
        new gw.metrics.F1({ "kind": "categorical", "average": "macro", "name": "f1" })
    ];
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "losses": [new gw.losses.SoftmaxCrossEntropy({ classWeights })], metrics,
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.003 })
    });
    await model.fit(makeDataset(training, oneHot, true), {
        "epochs": 100,
        "validationData": makeDataset(validation, oneHot),
        "earlyStopping": { "monitor": "f1", "mode": "max", "patience": 10 }
    });
    const result = await model.evaluate(makeDataset(test, oneHot));
    console.log((label.padEnd(15) + result.metrics.map((value) => value.toFixed(3).padEnd(15)).join("")).trimEnd());
    await model.dispose();
}
