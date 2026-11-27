import assert from "node:assert/strict";
import { test } from "node:test";
import { hashString, philox, Random } from "../src/core/random.js";
import { HeNormal, Zeros } from "../src/initializers/index.js";

const hex = (words) => words.map((word) => word.toString(16).padStart(8, "0"));

test("Philox4x32-10 matches the published test vectors", () => {
    // From the Random123 known-answer tests (Salmon et al.).
    assert.deepEqual(hex(philox([0, 0, 0, 0], [0, 0])), ["6627e8d5", "e169c58d", "bc57ac4c", "9b00dbd8"]);
    assert.deepEqual(
        hex(philox([0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff], [0xffffffff, 0xffffffff])),
        ["408f276d", "41c83b0e", "a20bc7c6", "6d5451fd"]
    );
    assert.deepEqual(
        hex(philox([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0])),
        ["d16cfe09", "94fdcceb", "5001e420", "24126ea1"]
    );
});

test("the same seed and name give the same numbers; another name gives others", () => {
    const first = new Random(42, "dense_1/kernel");
    const again = new Random(42, "dense_1/kernel");
    const other = new Random(42, "dense_2/kernel");
    const otherSeed = new Random(43, "dense_1/kernel");
    const draw = (random) => Array.from({ "length": 10 }, () => random.uint32());

    const numbers = draw(first);
    assert.deepEqual(draw(again), numbers);
    assert.notDeepEqual(draw(other), numbers);
    assert.notDeepEqual(draw(otherSeed), numbers);
    assert.equal(hashString("abc"), hashString("abc"));
    assert.notEqual(hashString("abc"), hashString("abd"));
});

test("uniform and normal have the right spread", () => {
    const random = new Random(7, "statistics");
    const count = 20000;
    let uniformSum = 0;
    let normalSum = 0;
    let normalSquares = 0;
    for (let i = 0; i < count; i++) {
        const u = random.uniform();
        assert.ok(u > 0 && u < 1);
        uniformSum += u;
        const n = random.normal();
        normalSum += n;
        normalSquares += n * n;
    }
    assert.ok(Math.abs(uniformSum / count - 0.5) < 0.01);
    assert.ok(Math.abs(normalSum / count) < 0.03);
    assert.ok(Math.abs(normalSquares / count - 1) < 0.05);
});

test("shuffle keeps every item and is repeatable", () => {
    const items = Array.from({ "length": 50 }, (_, index) => index);
    const shuffled = new Random(1, "order").shuffle([...items]);
    assert.notDeepEqual(shuffled, items);
    assert.deepEqual([...shuffled].sort((a, b) => a - b), items);
    assert.deepEqual(new Random(1, "order").shuffle([...items]), shuffled);
    for (let i = 0; i < 100; i++) {
        const value = new Random(i, "below").below(3);
        assert.ok(value === 0 || value === 1 || value === 2);
    }
});

test("initializers", () => {
    assert.deepEqual(Array.from(new Zeros().initialize([2, 3])), [0, 0, 0, 0, 0, 0]);

    // HeNormal: standard deviation sqrt(2 / inputs).
    const values = new HeNormal().initialize([200, 100], new Random(0, "kernel"));
    assert.equal(values.length, 20000);
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const deviation = Math.sqrt(values.reduce((a, b) => a + b * b, 0) / values.length);
    assert.ok(Math.abs(mean) < 0.005);
    assert.ok(Math.abs(deviation - Math.sqrt(2 / 200)) < 0.005);

    assert.equal(new HeNormal().seed, 0);
    assert.equal(new HeNormal({ "seed": 5 }).seed, 5);
});
