// Siblings: fused units of the same shape that do not depend on each other, merged into one, on a
// device with memory of its own (core/runtime/executable/sides.js), after fusion and the joins of
// products and reductions. Fusion groups work that data connects; a batch normalization's two sums
// divided by their count, its two running averages and the optimizer's updates of its scale and
// offset are each two kernels of one channel's values, which nothing connects. Each kernel of a
// step costs a few microseconds besides its work (ResNet-50's step: 1,377 dispatches, 762 of them
// under 5 µs). Only units of shapes without the batch dimension (a layer's channels, its
// variables), so that what is kept longer is small: a unit moves down to its sibling, so nothing
// between them may read what it computes.

import { hasBatch } from "../graph/batch.js";
import { sameShape } from "../graph/shape.js";

// How far ahead a unit's sibling is looked for, in units.
const WINDOW = 48;

/**
 * Returns the fused program with each plain fused unit of a shape without the batch dimension
 * merged into the next such unit of the same shape and side (`keyOf(unit)`) within WINDOW units,
 * where no unit from it up to that one reads what it computes and the two bind at most
 * `limit` buffers together: { fused: true, members, inputs, outputs, scopes } in the later one's
 * place, its members the earlier's then the later's.
 */
export function mergeSiblings(fused, keyOf, limit) {
    const units = [...fused.instructions];
    const { values } = fused;
    const plain = (unit) => unit !== null && unit.fused && !unit.product && !unit.reduction && !unit.statistics;
    const shapeOf = (unit) => values[unit.members[0].output].shape;
    let merged = false;
    for (let i = 0; i < units.length; i++) {
        const unit = units[i];
        if (!plain(unit) || hasBatch(shapeOf(unit))) {
            continue;
        }
        const made = new Set(unit.outputs);
        for (let j = i + 1; j < Math.min(units.length, i + 1 + WINDOW); j++) {
            const other = units[j];
            if (other === null) {
                continue;
            }
            if (plain(other) && keyOf(other) === keyOf(unit) && sameShape(shapeOf(other), shapeOf(unit)) && !other.inputs.some((input) => made.has(input))) {
                const inputs = [...new Set([...unit.inputs, ...other.inputs])];
                if (inputs.length + unit.outputs.length + other.outputs.length <= limit) {
                    units[j] = {
                        "fused": true,
                        "members": [...unit.members, ...other.members],
                        inputs,
                        "outputs": [...unit.outputs, ...other.outputs],
                        "scopes": [...new Set([...unit.scopes, ...other.scopes])]
                    };
                    units[i] = null;
                    merged = true;
                    break;
                }
            }
            if (other.inputs.some((input) => made.has(input))) {
                break;
            }
        }
    }
    return merged ? { ...fused, "instructions": units.filter((unit) => unit !== null) } : fused;
}
