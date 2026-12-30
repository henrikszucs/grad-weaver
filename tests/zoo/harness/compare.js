// What the zoo compares of a model on one resource (runs.js) with the PyTorch side (pytorch.js):
// the predictions (and a language model's tokens written, the best each time and by a beam
// search; an image model's gradient with respect to its images), the training step's loss and each chosen weight's change (by fit(), and
// where the spec asks through a loop of one's own too), and the run's losses, each
// against PyTorch's float64 on the CPU by the yardstick of agreement.js: PyTorch's own runs in the
// model's precision (float64 on CUDA; float32 on the CPU and on CUDA; bfloat16 under autocast).

import gw from "../../../src/index.js";
import { against, largestDifference, lossesAgainst, normDifference, searchedAgainst, writtenAgainst } from "./agreement.js";
import { inOurLayout, pytorchKeyOf } from "./layout.js";

// PyTorch's run that every other is measured from.
const REFERENCE = "float64-cpu";

// The Euclidean norm of values.
const norm = (values) => Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));

/** Each PyTorch run's changes in the training step: run name -> key -> { values, shape }. */
export async function pytorchChanges(pytorch) {
    const changes = new Map();
    for (const [name, bytes] of Object.entries(pytorch.steps)) {
        const { tensors } = await gw.data.readSafetensors(bytes);
        const values = new Map();
        for (const [key, tensor] of Object.entries(tensors)) {
            values.set(key, { "values": Float64Array.from(await tensor.data()), "shape": [...tensor.shape] });
            tensor.dispose();
        }
        changes.set(name, values);
    }
    return changes;
}

/**
 * The rows of a model in `precision` on one resource (`ours`, runOn()'s), against `pytorch`
 * (runPyTorch()'s) and its `changes` (pytorchChanges()'s); `conv1d`, the Dense layers whose
 * kernels were read from GPT-2's Conv1D (importWeights()'s option).
 */
export function compareWithPyTorch(ours, pytorch, changes, precision, { conv1d = false } = {}) {
    const { runs } = pytorch.results;
    const reference = runs.find(({ name }) => name === REFERENCE);
    const yardsticks = runs.filter(({ name }) => name !== REFERENCE && name.startsWith(`${precision}-`));
    const rows = [
        against("predictions", ours.predictions, reference.predictions, yardsticks.map(({ predictions }) => predictions), largestDifference),
        against("the step's loss", [ours.loss], [reference.step.loss], yardsticks.map(({ step }) => [step.loss]), largestDifference)
    ];
    if (ours.gradient) {
        rows.push(against("the images' gradient (ops.predict() in a Computation)", ours.gradient, reference.gradient, yardsticks.map(({ gradient }) => gradient), largestDifference));
    }
    if (ours.written) {
        rows.push(against("the decoding pass's scores", ours.decoded, reference.decoded, yardsticks.map(({ decoded }) => decoded), largestDifference));
        rows.push(writtenAgainst("the tokens written", ours.written, reference, yardsticks));
    }
    if (ours.searched) {
        const along = (sums) => sums.flat();
        rows.push(against("a beam search's sums along the reference's candidates", along(ours.searchedAlong), along(reference.searchedAlong), yardsticks.map(({ searchedAlong }) => along(searchedAlong)), largestDifference));
        rows.push(searchedAgainst("the tokens of a beam search", ours.searched, reference, yardsticks));
    }
    rows.push(...changeRows("in the step", ours.changes, ours, changes, [reference, ...yardsticks], conv1d));
    // The same step through a loop of one's own (ops.update() in a Computation), where it was taken.
    if (ours.loopChanges) {
        rows.push(against("the step's loss through a loop", [ours.loopLoss], [reference.step.loss], yardsticks.map(({ step }) => [step.loss]), largestDifference));
        rows.push(...changeRows("in a loop's step", ours.loopChanges, ours, changes, [reference, ...yardsticks], conv1d));
    }
    // The run's first steps against at least PyTorch's distance in the step's loss, rows[1].
    rows.push(...lossesAgainst("the run's loss", ours.losses, reference.losses, yardsticks.map(({ losses }) => losses), rows[1].pytorch));
    return rows;
}

// The rows of each weight's change (`ourChanges`, runOn()'s `changes` or `loopChanges`) `what`
// ("in the step"), against PyTorch's `changes` of the runs `[reference, ...yardsticks]`.
function changeRows(what, ourChanges, ours, changes, [reference, ...yardsticks], conv1d) {
    const rows = [];
    for (const [name, { shape, values, before }] of ourChanges) {
        const { key, kernel } = pytorchKeyOf(name, ours.types, (wanted) => changes.get(REFERENCE).has(wanted), conv1d);
        // Of several keys, their tensors one after another.
        const of = (run) => {
            const tensors = [key].flat().map((each) => changes.get(run.name).get(each));
            if (tensors.includes(undefined)) {
                throw new Error(`The PyTorch side's model has no "${[key].flat().join("\", \"")}", where our weight ${name} would be.`);
            }
            const [first] = tensors;
            const joined = tensors.length === 1 ? first : { "values": Float64Array.from(tensors.flatMap((tensor) => [...tensor.values])), "shape": [tensors.length, ...first.shape] };
            return inOurLayout(joined, shape, kernel);
        };
        // A state that is not trained (a moving average) is a value kept, in float32 in any
        // precision: its change measured against the value it is kept with after the step.
        const measure = ours.state.has(name)
            ? (changed, base) => norm(changed.map((change, index) => change - base[index])) / norm(base.map((change, index) => before[index] + change))
            : normDifference;
        rows.push(against(`a weight's change ${what}, ${name}`, values, of(reference), yardsticks.map(of), measure));
    }
    return rows;
}

/**
 * In float16, the steps that loss scaling skipped in the training step and in the run (runOn()'s
 * `skipped`), against those that GradScaler skipped in PyTorch's float16 runs: a count that one of
 * them has passes. In any other precision, none.
 */
export function skippedRows(ours, pytorch, precision) {
    if (precision !== "float16") {
        return [];
    }
    const yardsticks = pytorch.results.runs.filter(({ name }) => name.startsWith("float16-"));
    return [["step", "the training step"], ["run", "the run"]].map(([part, what]) => {
        const theirs = yardsticks.map(({ skipped }) => skipped[part]);
        return { "what": `the steps that loss scaling skipped, in ${what}`, "ours": ours.skipped[part], "pytorch": Math.max(...theirs), "noise": false, "passes": theirs.includes(ours.skipped[part]) };
    });
}
