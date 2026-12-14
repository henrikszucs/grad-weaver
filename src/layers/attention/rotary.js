// Rotary positions (RoFormer, Su et al. 2021), the option `rotary` of MultiHeadAttention and
// GroupQueryAttention: each head's queries and keys are rotated by their positions before the
// attention op, so that a score depends on how far apart a step and a position are. Feature i of
// the first half of a head is paired with feature i + size / 2 of the second, as Hugging Face's
// Llama pairs them (rotate_half), and the pair at position p is turned by the angle
// p * base^(-2i / size):
//     x[i]            -> x[i] * cos - x[i + size / 2] * sin
//     x[i + size / 2] -> x[i + size / 2] * cos + x[i] * sin
// The cosines and sines are constants, calculated in float64 and rounded to the dtype of the
// values; the rotation is slices, a concat, two products and a sum.

import { inDType } from "../../activations/shared.js";
import { getDType } from "../../core/dtype/index.js";

const BASE = 10000;

/**
 * The option `rotary` of `layer`, whose heads have queries and keys of `size` numbers, checked:
 * null (false, the default), or { base } (true: 10000, or { base }).
 */
export function rotaryOption(layer, value = false, size) {
    if (value === false) {
        return null;
    }
    const plain = value !== null && typeof value === "object" && !Array.isArray(value);
    if (value !== true && !(plain && Object.keys(value).every((key) => key === "base"))) {
        throw new TypeError(`Layer "${layer.name}": "rotary" must be true, false or { base }.`);
    }
    const { base = BASE } = value === true ? {} : value;
    if (typeof base !== "number" || !Number.isFinite(base) || !(base > 1)) {
        throw new TypeError(`Layer "${layer.name}": the "base" of "rotary" must be a number above 1.`);
    }
    if (size % 2 !== 0) {
        throw new RangeError(`Layer "${layer.name}": "rotary" turns pairs of each head's features, so the heads' queries and keys need an even size, but it is ${size}.`);
    }
    return { base };
}

/**
 * The factors of positions 0 to length - 1 for heads of `size` numbers, in float64, a row of
 * `size` per position: { cos, sin }, the cosine of each feature's angle, and its sine with the
 * sign it has in the rotation (minus in the first half of a row).
 */
export function rotaryFactors(length, size, base = BASE) {
    const half = size / 2;
    const cos = new Float64Array(length * size);
    const sin = new Float64Array(length * size);
    for (let position = 0; position < length; position++) {
        for (let pair = 0; pair < half; pair++) {
            const angle = position * base ** (-2 * pair / size);
            const at = position * size + pair;
            cos[at] = Math.cos(angle);
            cos[at + half] = cos[at];
            sin[at] = -Math.sin(angle);
            sin[at + half] = Math.sin(angle);
        }
    }
    return { cos, sin };
}

// The factors as constants [length, size] in the dtype that `x` is multiplied in: its own, or
// float32 for a packed float, which holds too few values for them.
function constants(ops, x, length, base) {
    const size = x.shape.at(-1);
    const dtype = getDType(x.dtype).packed ? "float32" : x.dtype;
    const { cos, sin } = rotaryFactors(length, size, base);
    return { "cos": ops.constant(cos, [length, size], dtype), "sin": ops.constant(sin, [length, size], dtype) };
}

// x [batch, length, heads, size] times factors that broadcast to it: x * cos + swapped(x) * sin,
// where swapped(x) is x with the halves of its last axis exchanged. In the dtype of x.
function turned(ops, x, cos, sin) {
    const half = x.shape[3] / 2;
    const swapped = ops.concat([ops.slice(x, 3, half, half), ops.slice(x, 3, 0, half)], 3);
    return inDType(ops, ops.add(ops.mul(x, cos), ops.mul(swapped, sin)), x.dtype);
}

/** x [batch, length, heads, size], each position rotated by its number, from 0. */
export function rotated(ops, x, { base }) {
    const [, length, , size] = x.shape;
    const { cos, sin } = constants(ops, x, length, base);
    return turned(ops, x, ops.reshape(cos, [1, length, 1, size]), ops.reshape(sin, [1, length, 1, size]));
}

/**
 * x [batch, 1, heads, size], one step of a decoding pass, rotated by `position` (an int32 scalar
 * of the graph) of a context of `length` positions: the factors that rotated() gives that
 * position.
 */
export function rotatedAt(ops, x, position, length, { base }) {
    const size = x.shape[3];
    const { cos, sin } = constants(ops, x, length, base);
    const row = (table) => ops.reshape(ops.gather(table, ops.reshape(position, [1])), [1, 1, 1, size]);
    return turned(ops, x, row(cos), row(sin));
}
