// What gw.precision.suggest() may narrow, and what it weighs (see "Measuring" in
// docs/plans/done/2026-12-01-precision-optimization.md): the weights that the inference pass reads, at
// their dtypes' bits in a file. A weight takes the given dtypes that its own holds exactly and
// that weigh less: its values rounded to one of them are values of its own dtype, so that a copy
// of the model whose weights are set to them calculates what the applied plan does (suggest.js).
// (Layer outputs are not suggested: rounded by a cast after the op that makes them, they cost a
// copy where they were to save one, see the plan.)

import { promote } from "../core/dtype/index.js";
import { sizeOf } from "../core/graph/shape.js";
import { byteLengthOf } from "../model/file/format.js";
import { ancestorsOf, rootsOf } from "./tensors.js";

/** The bytes of a model's weights (tensorsOf()) in a file, with a plan's dtypes (checkPlan()). */
export function fileBytesOf(tensors, plan) {
    let bytes = 0;
    for (const { name, dtype, shape } of tensors.weights.values()) {
        bytes += byteLengthOf(plan.weights.get(name) ?? dtype, sizeOf(shape));
    }
    return bytes;
}

/**
 * The weights of a saved form ({ graph, model }) and its tensors (tensorsOf()) that the
 * inference pass reads and that one of `dtypes` makes lighter: [{ kind, name, shape, dtype,
 * dtypes (the heaviest first), bytes(dtype) }].
 */
export function candidatesOf({ graph: data, model }, tensors, dtypes) {
    const read = new Set([...ancestorsOf(data.nodes, rootsOf(model, "inference"))]
        .filter((index) => data.nodes[index].op === "read")
        .map((index) => data.nodes[index].attrs.variable));
    const candidates = [];
    for (const { name, dtype, shape } of tensors.weights.values()) {
        const bytes = (each) => byteLengthOf(each, sizeOf(shape));
        const lighter = dtypes.filter((each) => each !== dtype && promote(each, dtype) === dtype && bytes(each) < bytes(dtype)).sort((a, b) => bytes(b) - bytes(a));
        if (lighter.length > 0 && read.has(name)) {
            candidates.push({ "kind": "weight", name, "shape": [...shape], dtype, "dtypes": lighter, bytes });
        }
    }
    return candidates;
}
