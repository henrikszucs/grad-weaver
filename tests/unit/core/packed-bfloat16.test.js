// bfloat16's own loops (src/core/packed/bfloat16.js): quantize, encode and decode through float32's
// bits, against the loops of the codec of floats (createPacked() on floatCodec(), which bfloat16 had
// before), bit for bit: every code, every midpoint between neighbours and the float64 and float32
// numbers beside it, the specials and float64s drawn from a seed; as Float32Array, Float64Array and
// arrays. Every float32 was checked once, over all 2^32 patterns
// (docs/plans/done/2026-12-29-faster-bfloat16-starts.md).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { castValues, getDType } from "../../../src/core/dtype/index.js";
import { createPacked, floatCodec } from "../../../src/core/packed/index.js";

const codec = floatCodec({ "exponentBits": 8, "mantissaBits": 7, "ieee": true });
const theCodec = createPacked(16, codec, Float32Array);
const { packed } = getDType("bfloat16");

// The float64 next to `x` toward `direction` (1 or -1).
function next(x, direction) {
    if (x === 0) {
        return direction * Number.MIN_VALUE;
    }
    const view = new Float64Array([x]);
    const bits = new BigInt64Array(view.buffer);
    bits[0] += (x > 0) === (direction > 0) ? 1n : -1n;
    return view[0];
}

// The numbers the loops are checked on.
function numbers() {
    const found = [];
    for (let code = 0; code < 65535; code++) {
        const [a, b] = [codec.valueOf(code), codec.valueOf(code + 1)];
        if (!Number.isFinite(a) || !Number.isFinite(b) || (code & 0x7fff) === 0x7fff) {
            continue;
        }
        const middle = (a + b) / 2;
        const single = Math.fround(middle);
        found.push(a, middle, next(middle, 1), next(middle, -1), Math.fround(next(single, 1)), Math.fround(next(single, -1)));
    }
    const largest = codec.valueOf(0x7f7f);
    found.push(0, -0, NaN, -NaN, Infinity, -Infinity, largest, -largest, next(largest, 1), 3.4e38, -3.4e38, 3.4028234663852886e38, 1e300, -1e300,
        Number.MIN_VALUE, -Number.MIN_VALUE, 2 ** -149, -(2 ** -149), 2 ** -150, 2 ** -134, 2 ** -133, 1.5 * 2 ** -133, 2 ** -126, next(2 ** -126, -1));
    let state = 20261229;
    const random = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 2 ** 32;
    };
    for (let i = 0; i < 200000; i++) {
        found.push((random() < 0.5 ? -1 : 1) * random() * 2 ** Math.floor(random() * 300 - 150));
    }
    return found;
}

// The bits of a typed array's elements, as bytes.
const bytesOf = (values) => new Uint8Array(values.buffer, values.byteOffset, values.byteLength);

test("bfloat16 decodes every code as the codec does, a NaN code to the quiet NaN", () => {
    const codes = Uint16Array.from({ "length": 65536 }, (_, code) => code);
    const values = packed.decode(bytesOf(codes), codes.length);
    assert.equal(values.constructor, Float32Array);
    const words = new Uint32Array(values.buffer);
    for (let code = 0; code < 65536; code++) {
        const expected = codec.valueOf(code);
        if (Number.isNaN(expected)) {
            assert.equal(words[code], 0x7fc00000, `code ${code.toString(16)}`);
        } else {
            assert.ok(Object.is(values[code], expected), `code ${code.toString(16)}: ${values[code]}, not ${expected}`);
        }
    }
    assert.deepEqual(bytesOf(values), bytesOf(theCodec.decode(bytesOf(codes), codes.length)));
});

test("bfloat16 encodes and quantizes numbers as the codec does: float64s, float32s and arrays", () => {
    const doubles = Float64Array.from(numbers());
    for (const values of [doubles, Float32Array.from(doubles), Array.from(doubles.subarray(0, 50000))]) {
        const kind = values.constructor.name;
        const codes = new Uint16Array(packed.encode(values).buffer);
        const expected = new Uint16Array(theCodec.encode(values).buffer);
        for (let i = 0; i < expected.length; i++) {
            if (codes[i] !== expected[i]) {
                assert.fail(`${kind} ${values[i]}: code ${codes[i].toString(16)}, not ${expected[i].toString(16)}`);
            }
        }
        assert.deepEqual(bytesOf(packed.quantize(values)), bytesOf(theCodec.quantize(values)), kind);
    }
});

test("bfloat16 decodes bytes at any offset, and refuses bytes of another length", () => {
    const codes = packed.encode(Float32Array.of(1, -2, NaN, -0, Infinity, 3.39e38));
    const odd = new Uint8Array(codes.length + 1).subarray(1);
    odd.set(codes);
    const values = Array.from(packed.decode(odd, 6));
    assert.deepEqual(values, [1, -2, NaN, -0, Infinity, codec.valueOf(0x7f7f)]);
    // A Node Buffer's slice() is a view, not a copy.
    const buffer = Buffer.alloc(codes.length + 1).subarray(1);
    buffer.set(codes);
    assert.deepEqual(Array.from(packed.decode(buffer, 6)), values);
    assert.throws(() => packed.decode(codes, 5), /5 elements of 16 bits need 10 bytes, but got 12\./);
});

test("a bfloat16 tensor keeps the codec's codes: values given, bytes, data() and casts", async () => {
    const values = Float64Array.of(1 / 3, -0, NaN, 1e39, -1e-45, 65504.5, 2 ** -134);
    const tensor = new gw.data.Tensor(values, [7], { "dtype": "bfloat16" });
    assert.deepEqual(await tensor.bytes(), theCodec.encode(values));
    assert.deepEqual(bytesOf(await tensor.data()), bytesOf(theCodec.quantize(values)));
    assert.deepEqual(bytesOf(castValues(values, "bfloat16")), bytesOf(theCodec.quantize(values)));
    const back = gw.data.Tensor.fromBytes(await tensor.bytes(), [7], "bfloat16");
    assert.deepEqual(bytesOf(await back.data()), bytesOf(await tensor.data()));
    tensor.dispose();
    back.dispose();
});
