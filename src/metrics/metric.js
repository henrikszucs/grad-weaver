// Metric: the base class of all metrics, and valuesIn(), which counts the values of a batch
// for the built-in ones. See "Losses and metrics" in docs/plans/2026-11-27-core-architecture.md.
//
// A metric has two parts, both written in ops: update() adds one batch to accumulator
// variables, and result() computes the value from them. Every pass over a dataset (an epoch of
// training, an evaluation) counts in accumulators of its own, which start from zero, so the value
// covers the whole pass, not the last batch.

import { isBatch } from "../core/graph/batch.js";
import { nextName, requireName, typeNameOf } from "../core/naming.js";
import { requireClassOptions } from "../core/options.js";

const STATE = Symbol("gradweaver.metric.state");

// For the model: where a metric's accumulators are being declared.
export function metricState(metric) {
    return metric[STATE];
}

export class Metric {
    static className = "Metric";
    static options = ["name", "output"];

    /**
     * @param options
     * - name:   default: generated from the class name and a counter
     * - output: index of the model output this metric measures. Default 0.
     */
    constructor(options = {}) {
        requireClassOptions(options, new.target, "Metric options", "metrics");
        const { name, output = 0 } = options;
        requireName(name, "A metric's");
        if (!Number.isInteger(output) || output < 0) {
            throw new TypeError("A metric's \"output\" must be the index of a model output.");
        }
        this.name = name ?? nextName(typeNameOf(this));
        this.output = output;
        Object.defineProperty(this, STATE, { "value": { "building": null } });
    }

    // Custom metrics: declare accumulator variables here.
    build() {}

    // Custom metrics: add one batch to the accumulators, with ops.assign().
    update(yTrue, yPred, ops) {
        throw new Error(`Metric "${this.name}" does not implement update(yTrue, yPred, ops).`);
    }

    // Custom metrics: return the value (a scalar) computed from the accumulators.
    result(ops) {
        throw new Error(`Metric "${this.name}" does not implement result(ops).`);
    }

    // The targets this metric takes for an output, as Loss.targetOf() describes them: by default
    // the output's own shape and dtype. They must be those of the output's loss.
    targetOf(output) {
        return { "shape": [...output.shape], "dtype": output.dtype };
    }

    // Declares an accumulator. Only inside build(). Accumulators start at zero by default,
    // are never trained, and default to float64 so that long sums stay accurate.
    addVariable(name, shape, options = {}) {
        const building = this[STATE].building;
        if (!building) {
            throw new Error(`Metric "${this.name}": addVariable() can only be called inside build().`);
        }
        return building.graph.addVariable(`${building.prefix}/${name}`, shape, {
            "dtype": options.dtype ?? "float64",
            "initializer": options.initializer ?? null,
            "trainable": false
        });
    }
}

// How many values a batch has along all axes but the last `skip`: the batch size times the
// sizes of the other axes, as a float64 that an accumulator can add.
export function valuesIn(ops, tensor, skip = 0) {
    const sizes = tensor.shape.slice(0, tensor.shape.length - skip).filter((dimension) => !isBatch(dimension));
    return ops.mul(ops.cast(ops.dim(tensor, 0), "float64"), sizes.reduce((a, b) => a * b, 1));
}
