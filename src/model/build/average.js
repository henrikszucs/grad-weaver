// The running averages of the trained weights (an optimizer's `ema`): for every variable the
// optimizer updates, a variable "optimizer/<name>/average" that each update moves towards the
// new weight, average <- decay · average + (1 - decay) · weight, and that starts as the weight
// after the first update (a flag, "optimizer/averaging", says that there was one). They are state
// of the optimizer: a checkpoint keeps them, a model file does not. Reading them in the place
// of the weights is model/averages.js.

import { runningAverage } from "../../optimizers/optimizer.js";

// graph -> [{ flag, names }]: per optimizer that averages, the name of its flag and name -> the
// name of the average, of the variables it updates.
const AVERAGES = new WeakMap();

/** The averages of a graph, [{ flag, names: Map }] (one per optimizer that averages), or null. */
export const averagesOf = (graph) => AVERAGES.get(graph) ?? null;

/**
 * Emits the averages' updates after an optimizer's update of the variables `names`, whose
 * assignments are among `assigns`, where the optimizer averages (its `ema`); emitted where the
 * update is, so that reads give the masters; the caller collects the "assign" nodes.
 */
export function emitAverages(graph, ops, optimizer, names, assigns) {
    const { ema = null } = optimizer;
    if (ema === null) {
        return;
    }
    const flag = graph.addVariable("optimizer/averaging", [], { "dtype": "int32", "trainable": false });
    const first = ops.equal(ops.read(flag), 0);
    ops.assign(flag, ops.constant(1, [], "int32"));
    const averages = new Map();
    for (const name of names) {
        const assigned = assigns.find((node) => node.attrs.variable === name);
        if (assigned === undefined) {
            continue;
        }
        const variable = graph.getVariable(name);
        const [value] = assigned.inputs;
        const average = graph.addVariable(`optimizer/${name}/average`, variable.shape, { "dtype": variable.dtype, "masterDType": variable.masterDType, "trainable": false });
        ops.assign(average, ops.select(first, value, runningAverage(ops, ops.read(average), value, ema.decay)));
        averages.set(name, average.name);
    }
    AVERAGES.set(graph, [...AVERAGES.get(graph) ?? [], { "flag": flag.name, "names": averages }]);
}
