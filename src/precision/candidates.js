// What gw.precision.suggest() may narrow, and what it weighs (see "Measuring" in
// docs/plans/done/2026-12-01-precision-optimization.md): the weights that the inference pass reads, at
// their dtypes' bits in a file, an int8 or int4 weight's with its scales. A weight takes the given
// dtypes that a copy of the model can measure exactly and that weigh less: the copy's weights are
// set to their values rounded to a plan's dtypes (suggest.js), and they must calculate what the
// applied plan does (edit.js). A float qualifies where the weight's own dtype holds its values;
// int8 and int4 (docs/plans/done/2026-12-06-integer-weights.md) where the weight has two
// dimensions or more and is float32 or float64 without a master, the dtype the values its codes
// stand for are calculated in. (Layer outputs are not suggested: rounded by a cast after the op
// that makes them, they cost a copy where they were to save one, see the plan.)

import { getDType, promote } from "../core/dtype/index.js";
import { sizeOf } from "../core/graph/shape.js";
import { byteLengthOf } from "../model/file/format.js";
import { masterFor } from "./plan.js";
import { ancestorsOf, rootsOf } from "./tensors.js";

/**
 * The bytes a weight of a model (tensorsOf()) takes in a file in `dtype`, its own by default:
 * its values, or an int8 or int4 weight's codes and its scales, one per channel of the last axis
 * in the dtype its master is kept in.
 */
export function weightBytes({ "dtype": own, masterDType, shape }, dtype = own) {
    const values = byteLengthOf(dtype, sizeOf(shape));
    return getDType(dtype).kind === "int" ? values + byteLengthOf(masterFor(dtype, masterDType), shape.at(-1)) : values;
}

/** The bytes of a model's weights (tensorsOf()) in a file, with a plan's dtypes (checkPlan()). */
export function fileBytesOf(tensors, plan) {
    let bytes = 0;
    for (const weight of tensors.weights.values()) {
        bytes += weightBytes(weight, plan.weights.get(weight.name));
    }
    return bytes;
}

// True if a copy of the model whose weight is set to its values rounded to `dtype` calculates what
// the applied plan does (see the top of this file). A scaled weight takes none: its reads round.
function measurable({ "dtype": own, masterDType, shape }, dtype) {
    if (getDType(dtype).kind === "int") {
        return shape.length >= 2 && own === masterDType && masterFor(dtype, own) === own;
    }
    return promote(dtype, own) === own;
}

/**
 * The weights of a saved form ({ graph, model }) and its tensors (tensorsOf()) that the
 * inference pass reads and that one of `dtypes` makes lighter: [{ kind, name, shape, dtype,
 * masterDType, dtypes (the heaviest first), bytes(dtype) }].
 */
export function candidatesOf({ graph: data, model }, tensors, dtypes) {
    const read = new Set([...ancestorsOf(data.nodes, rootsOf(model, "inference"))]
        .filter((index) => data.nodes[index].op === "read")
        .map((index) => data.nodes[index].attrs.variable));
    const candidates = [];
    for (const weight of tensors.weights.values()) {
        const { name, dtype, masterDType, shape } = weight;
        const bytes = (each) => weightBytes(weight, each);
        const lighter = dtypes.filter((each) => each !== dtype && measurable(weight, each) && bytes(each) < bytes(dtype)).sort((a, b) => bytes(b) - bytes(a));
        if (lighter.length > 0 && read.has(name)) {
            candidates.push({ "kind": "weight", name, "shape": [...shape], dtype, masterDType, "dtypes": lighter, bytes });
        }
    }
    return candidates;
}
