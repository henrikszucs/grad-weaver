// The values that the conformance sweep (tests/conformance/conformance.test.js) feeds the ops: the dtypes it
// sweeps, the edge values of each, and numbers from a seed. Free of Node, so that the GPU pages
// can run the same cases (step 3 of docs/plans/done/2026-12-08-solid-backends.md).

import { castValues, getDType } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Codebook } from "../../../src/dtypes/index.js";

const CODEBOOK = new Codebook({ "levels": [-1.5, 0, 0.25, 2] }).name;

// Every built-in dtype, and one of each kind that a name or a class makes: packed integers, a
// packed float without infinities and one with them, and a codebook.
export const DTYPES = Object.freeze([
    "float32", "float64", "float16", "bfloat16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1",
    "int8", "int16", "int32", "uint8", "uint16", "uint32", "int4", "uint4", "bool",
    "int5", "uint3", "float6_e3m2", "float12_e5m6_ieee", CODEBOOK
]);

// Numbers at the edges of what floats do: signed zeros, halves (ties when rounded), values that
// round or overflow in narrow floats, subnormals of float16 and float32, the largest finite
// values, and the specials. Each dtype gets them rounded to what it holds.
const FLOAT_EDGES = [
    0, -0, 1, -1, 0.5, -0.5, 1.5, -2.5, 3, -7.75, 0.1, -0.3, 100.25, -1000, 65504, 65520, 1e5,
    3.4028234663852886e38, -3.4028234663852886e38, 1e-3, 6e-8, 1e-40, 5e-324, 1e300, NaN,
    Infinity, -Infinity
];

// Integers at the edges of every width: around 0, and the limits of 8, 16 and 32 bits, signed
// and not. Each dtype gets them as a cast makes them: wrapped (native) or saturated (packed).
const INT_EDGES = [
    0, 1, -1, 2, -2, 3, -7, 7, -8, 8, 15, 16, 100, -100, 127, -128, 128, 255, 256, 32767, -32768,
    65535, 65536, 2147483647, -2147483648, 4294967295
];

// The first of each value, by Object.is: -0 and 0 both stay, NaN once.
function distinct(values) {
    const kept = [];
    for (const value of values) {
        if (!kept.some((other) => Object.is(other, value))) {
            kept.push(value);
        }
    }
    return kept;
}

// The edge values a dtype holds, each once.
export function edgeValues(dtype) {
    const { kind } = getDType(dtype);
    const source = kind === "bool" ? [0, 1] : (kind === "int" ? INT_EDGES : FLOAT_EDGES);
    return distinct(Array.from(castValues(source, dtype)));
}

// Numbers in [0, 1) from a seed (the mulberry32 generator), the same on every run.
export function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);

/**
 * The values of one input of a case, as plain numbers of `dtype`, for a tensor of `shape`:
 * - "edges": the dtype's edge values, repeated to fill the shape;
 * - "random" (the default): numbers from `seed` in `range` (default [-4, 4]), in steps of 1/64
 *   so that sums of them are exact in float32, then rounded to the dtype;
 * - "indices": whole numbers from -1 to `below` (both of which name nothing), int32;
 * - an array: those values, repeated.
 */
export function valuesOf(input, shape, dtype, seed) {
    const size = sizeOf(shape);
    const { values = "random", range = [-4, 4], below = 1 } = input;
    if (Array.isArray(values) || values === "edges") {
        const source = values === "edges" ? edgeValues(dtype) : values;
        return Array.from(castValues(Array.from({ "length": size }, (_, index) => source[index % source.length]), dtype));
    }
    const next = randomNumbers(seed);
    if (values === "indices") {
        return Array.from({ "length": size }, () => Math.floor(next() * (below + 2)) - 1);
    }
    if (values !== "random") {
        throw new TypeError(`A conformance case's values are "edges", "random", "indices" or an array, not ${JSON.stringify(values)}.`);
    }
    const [low, high] = range;
    const numbers = Array.from({ "length": size }, () => Math.round((low + next() * (high - low)) * 64) / 64);
    return Array.from(castValues(numbers, dtype));
}

// The shape a case's input is fed with: its `feed`, where its shape has the batch dimension.
export function feedShape(input) {
    if (input.shape.some((size) => size === BATCH)) {
        if (!input.feed) {
            throw new TypeError("A conformance input whose shape has the batch dimension needs a `feed` shape.");
        }
        return input.feed;
    }
    return input.shape;
}
