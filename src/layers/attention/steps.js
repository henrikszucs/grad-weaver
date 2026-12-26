// One step of the attention layers with heads (AttentionHeads.decode(), heads.js) in a decoding
// pass (model/build/decoding.js), of the two kinds that work one step at a time:
// - a causal self-attention: the step's key and value go into caches, [batch, positions,
//   keyValueHeads, size], at context.position, and its query attends to the positions up to it.
//   A mask of the sequence written goes into a cache of its own beside them ("mask", [batch,
//   positions]), so that the positions stay masked as they were written; a mask that is held
//   (context.isHeld()) is used as it is;
// - an attention of the step to held sequences (an encoder's output): their keys and values are
//   those that call() projected, held (context.held()), and so is its mask.
// With rotary positions, the step's query and key are rotated by its position: the cache holds
// keys rotated already, as call() prefills it, and held keys are as call() rotated them.

import { differsFrom } from "../mask.js";
import { notStepwise } from "../options.js";
import { rotatedAt } from "./rotary.js";

// A mask as bools (numbers other than 0 allow).
const allows = (ops, mask) => (mask.dtype === "bool" ? mask : differsFrom(ops, mask, 0));

/**
 * The mask of a step, [batch, positions] bools, that `layer` reads for `positions` positions: one
 * that is held, as it is, or of the step, put into the cache "mask" at the step's position
 * (`here`, [1, positions] bools). Refuses a mask per step and position.
 */
function stepMask(layer, ops, context, mask, positions, here) {
    if (mask.shape.length !== 2) {
        throw notStepwise(layer, "takes a mask per step and position, which does not work one step at a time");
    }
    if (context.isHeld(mask)) {
        return allows(ops, mask);
    }
    if (here === null) {
        throw notStepwise(layer, "attends to held sequences with a mask of the step, which does not work one step at a time");
    }
    const cache = ops.select(here, allows(ops, mask), context.state("mask", [positions], "bool"));
    context.setState("mask", cache);
    return cache;
}

/**
 * One step of `layer` (see above) on its inputs, with `helpers` (heads.js: project, perHead,
 * repeated): [batch, 1, outputs].
 */
export function attentionStep(layer, inputs, ops, context, { project, perHead, repeated }) {
    const sequences = layer.mask ? inputs.slice(0, -1) : inputs;
    const mask = layer.mask ? inputs.at(-1) : null;
    const [x, value = x, key = value] = sequences;
    const { heads, keyValueHeads, keyDim, valueDim, projections } = layer;
    const { position, length } = context;
    const self = key === x && value === x && !context.isHeld(x);
    if (!self && (context.isHeld(x) || !context.isHeld(key) || !context.isHeld(value))) {
        throw notStepwise(layer, "is not a causal self-attention, nor an attention of the steps to sequences given once per sequence, the kinds that work one step at a time");
    }
    if (!self && layer.causal) {
        throw notStepwise(layer, "is a causal attention to sequences given once per sequence, which does not work one step at a time");
    }
    if (self && !layer.causal) {
        throw notStepwise(layer, "is not a causal self-attention, the only self-attention that works one step at a time");
    }
    const turn = (step) => (layer.rotary ? rotatedAt(ops, step, position, length, layer.rotary) : step);
    const queries = turn(perHead(ops.mul(project(x, projections.query), 1 / Math.sqrt(keyDim)), heads, keyDim));
    let keys;
    let values;
    let allowed;
    if (self) {
        // [1, positions, 1, 1]: each position's number, and the one of this step.
        const numbers = ops.constant(Int32Array.from({ length }, (_, index) => index), [1, length, 1, 1], "int32");
        const here = ops.equal(numbers, position);
        const cached = (name, size, projection, placed = (step) => step) => {
            const step = placed(perHead(project(x, projection), keyValueHeads, size));
            const cache = ops.select(here, step, context.state(name, [length, keyValueHeads, size], step.dtype));
            context.setState(name, cache);
            return cache;
        };
        keys = cached("key", keyDim, projections.key, turn);
        values = cached("value", valueDim, projections.value);
        // The positions up to this step's: [1, 1, 1, positions].
        allowed = ops.logicalNot(ops.greater(ops.reshape(numbers, [1, 1, 1, length]), position));
        if (mask !== null) {
            const kept = stepMask(layer, ops, context, mask, length, ops.reshape(here, [1, length]));
            allowed = ops.logicalAnd(allowed, ops.reshape(kept, [kept.shape[0], 1, 1, length]));
        }
    } else {
        keys = context.held("key");
        values = context.held("value");
        const positions = keys.shape[1];
        allowed = mask === null ? null : ops.reshape(stepMask(layer, ops, context, mask, positions, null), [mask.shape[0], 1, 1, positions]);
    }
    const mixed = ops.attention(queries, repeated(keys), repeated(values), allowed, false);
    return project(ops.reshape(mixed, [mixed.shape[0], 1, heads * valueDim]), projections.output);
}
