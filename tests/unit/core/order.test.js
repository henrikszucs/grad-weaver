// The orders of core/order.js against a sort with a comparison function, argSort's order: NaN above
// every number, -0 and +0 equal, ties by position both ways. Rows of float32s (the radix sort),
// of float64s that are not float32s (the comparison function), of int32s; with ties, infinities,
// NaN, strides, and every k from 0 to past the heap's limit.

import assert from "node:assert/strict";
import { test } from "node:test";
import { bestOf, orderOf, topOf } from "../../../src/core/order.js";
import { Random } from "../../../src/core/random.js";

const random = new Random(30, "order");

// The order by a comparison function: from the largest or the smallest, NaN the largest.
function sorted(values, first, count, largest, stride) {
    const at = (j) => values[first + j * stride];
    const rank = (value) => (value !== value ? Infinity : value);
    return Array.from({ "length": count }, (_, j) => j).sort((a, b) => {
        const [x, y] = [at(a), at(b)];
        const nanFirst = (x !== x) - (y !== y);
        if (nanFirst !== 0) {
            return largest ? -nanFirst : nanFirst;
        }
        const difference = x !== x ? 0 : rank(x) - rank(y);
        return (largest ? -difference : difference) || a - b;
    });
}

// A row of `count` numbers from a few, so that they tie, with the edges among them.
function row(count, kind) {
    const few = kind === "int32" ? [3, -7, 0, 2 ** 30, -(2 ** 31), 5] : [1.5, -0, 0, Infinity, -Infinity, NaN, 3.25, -2, 1e-40, 7];
    const values = Array.from({ "length": count }, () => (random.below(3) === 0 ? few[random.below(few.length)] : random.normal() * 4));
    if (kind === "float32") {
        return Float32Array.from(values);
    }
    if (kind === "int32") {
        return Int32Array.from(values, (value) => Math.trunc(value * 1000));
    }
    // float64s that float32 cannot hold, beside some it can.
    return Float64Array.from(values, (value, index) => (index % 3 === 0 ? value : value + 1e-12));
}

test("orderOf: argSort's order, from the largest and from the smallest, for float32s, float64s and int32s, along strides", () => {
    for (const kind of ["float32", "float64", "int32"]) {
        for (const count of [0, 1, 2, 7, 64, 1000, 5000]) {
            for (const stride of [1, 3]) {
                const values = row(count * stride + 2, kind);
                for (const largest of [true, false]) {
                    const expected = sorted(values, 2, count, largest, stride);
                    assert.deepEqual(Array.from(orderOf(values, 2, count, largest, stride)), expected, `${kind}, ${count}, stride ${stride}, largest ${largest}`);
                }
            }
        }
    }
});

test("topOf: the first k of the order, by the heap and past its limit, k from 0 to the whole row", () => {
    for (const kind of ["float32", "float64", "int32"]) {
        for (const count of [1, 9, 100, 3000]) {
            const values = row(count, kind);
            for (const largest of [true, false]) {
                const expected = sorted(values, 0, count, largest, 1);
                for (const k of new Set([0, 1, 2, 5, Math.floor(count / 8), Math.floor(count / 8) + 1, count - 1, count].filter((value) => value >= 0 && value <= count))) {
                    assert.deepEqual(Array.from(topOf(values, 0, count, k, largest)), expected.slice(0, k), `${kind}, ${count}, k ${k}, largest ${largest}`);
                }
            }
        }
    }
});

test("bestOf: argMax's position, the first of the largest, or the first NaN", () => {
    assert.equal(bestOf(Float32Array.from([1, 3, -0, 3, 2]), 0, 5), 1);
    assert.equal(bestOf(Float32Array.from([-0, 0, -1]), 0, 3), 0);
    assert.equal(bestOf(Float32Array.from([1, Infinity, NaN, Infinity, NaN]), 0, 5), 2);
    assert.equal(bestOf(Float64Array.from([-Infinity, -Infinity]), 0, 2), 0);
    assert.equal(bestOf(Float32Array.from([NaN, 5]), 0, 2), 0);
    // Along a stride, from an offset: [9, 4, 9] at 1, 3, 5.
    assert.equal(bestOf(Int32Array.from([100, 9, 100, 4, 100, 9]), 1, 3, 2), 0);
    for (let round = 0; round < 50; round++) {
        const values = row(200, round % 2 === 0 ? "float32" : "float64");
        assert.equal(bestOf(values, 0, 200), sorted(values, 0, 200, true, 1)[0]);
    }
});
