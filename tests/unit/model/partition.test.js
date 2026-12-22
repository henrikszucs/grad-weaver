// The decisions behind the distribution of a model (src/model/distribution/), functions of plain
// numbers: where to cut a model into sections (partition()), against every division there is; and how
// to divide a batch among replicas (sharesOf(), balance()), against every division of small cases,
// and in groups (SpeedShares).

import assert from "node:assert/strict";
import { test } from "node:test";
import { Random } from "../../../src/core/random.js";
import { partition } from "../../../src/model/distribution/sections/partition.js";
import { balance, costFrom, PARTS, sharesOf, stepTime } from "../../../src/model/distribution/shares.js";
import { SpeedShares } from "../../../src/model/distribution/speed-shares.js";

// The time of a division ([{ resource, from, to }]), or Infinity where it does not fit.
function timeOf(parts, layers, resources) {
    let time = 0;
    for (const [index, { resource, from, to }] of parts.entries()) {
        const own = layers.slice(from, to);
        const bytes = own.reduce((sum, layer) => sum + layer.bytes[resource], 0) + Math.max(...own.map((layer) => layer.largest[resource]));
        if (bytes > resources[resource].limit || own.some((layer) => layer.on !== null && layer.on !== resource)) {
            return Infinity;
        }
        time += own.reduce((sum, layer) => sum + layer.work, 0) / resources[resource].speed;
        if (index > 0) {
            time += [parts[index - 1].resource, resource].reduce((sum, each) => sum + 2 * resources[each].latency + layers[from - 1].crossing / resources[each].bandwidth, 0);
        }
    }
    return time;
}

// Every division of layers among resources, each with one run of neighbours or none.
function* divisions(count, resources, from = 0, used = []) {
    if (from === count) {
        yield [];
        return;
    }
    for (let resource = 0; resource < resources; resource++) {
        if (!used.includes(resource)) {
            for (let to = from + 1; to <= count; to++) {
                for (const rest of divisions(count, resources, to, [...used, resource])) {
                    yield [{ resource, from, to }, ...rest];
                }
            }
        }
    }
}

test("partition() finds the fastest of all divisions that fit, or none where none does", () => {
    const random = new Random(7, "partition");
    const number = (low, high) => low + (high - low) * random.uniform();
    let without = 0;
    let several = 0;
    for (let round = 0; round < 150; round++) {
        const count = 1 + Math.floor(number(0, 6));
        const machines = 1 + Math.floor(number(0, 3));
        const layers = Array.from({ "length": count }, () => ({
            "work": number(1, 100), "crossing": number(1, 50), "on": number(0, 1) < 0.1 ? Math.floor(number(0, machines)) : null,
            "bytes": Array.from({ "length": machines }, () => number(1, 10)), "largest": Array.from({ "length": machines }, () => number(0, 3))
        }));
        const resources = Array.from({ "length": machines }, () => ({ "speed": number(1, 10), "limit": number(0, 1) < 0.2 ? Infinity : number(5, 40), "bandwidth": number(1, 50), "latency": number(0, 2) }));
        const best = Math.min(...[...divisions(count, machines)].map((parts) => timeOf(parts, layers, resources)));
        const found = partition(layers, resources);
        if (best === Infinity) {
            assert.equal(found, null);
            without++;
        } else {
            assert.ok(Math.abs(timeOf(found, layers, resources) - best) < 1e-9 * best, `round ${round}`);
            several += found.length > 1 ? 1 : 0;
        }
    }
    assert.ok(without > 5 && several > 20, `the cases are of every kind: ${without} without, ${several} with several sections`);
});

test("partition() of hundreds of layers on eight resources ends soon, in parts that fit", () => {
    const layers = Array.from({ "length": 400 }, (_, index) => ({ "work": 1 + index % 3, "bytes": new Array(8).fill(1), "largest": new Array(8).fill(0), "crossing": 1, "on": null }));
    const resources = Array.from({ "length": 8 }, (_, index) => ({ "speed": 1 + index, "limit": 60, "bandwidth": 100, "latency": 0.01 }));
    const start = performance.now();
    const parts = partition(layers, resources);
    assert.ok(performance.now() - start < 5000);
    assert.equal(parts[0].from, 0);
    assert.equal(parts.at(-1).to, 400);
    parts.forEach(({ from, to }, index) => {
        assert.ok(to - from <= 60 && to > from);
        assert.equal(from, index === 0 ? 0 : parts[index - 1].to);
    });
});

test("sharesOf() divides every sample, in proportion, with none for a weight of 0", () => {
    assert.deepEqual(sharesOf(32, [1, 1, 1]), [11, 11, 10]);
    assert.deepEqual(sharesOf(2, [1, 1, 1]), [1, 1, 0]);
    assert.deepEqual(sharesOf(30, [2, 1]), [20, 10]);
    assert.deepEqual(sharesOf(7, [0, 3, 1]), [0, 5, 2]);
    assert.deepEqual(sharesOf(1, [0, 0.1]), [0, 1]);
});

test("costFrom() tells what a share costs however small from what a sample adds", () => {
    const { fixed, each } = costFrom([{ "size": 10, "seconds": 7 }, { "size": 30, "seconds": 17 }]);
    assert.ok(Math.abs(fixed - 2) < 1e-12 && Math.abs(each - 0.5) < 1e-12);
    assert.deepEqual(costFrom([{ "size": 10, "seconds": 5 }]), { "fixed": 0, "each": 0.5 });
    // Noise that would make samples cost less than nothing.
    const odd = costFrom([{ "size": 10, "seconds": 5 }, { "size": 30, "seconds": 4 }]);
    assert.ok(odd.each > 0 && odd.fixed >= 0);
});

test("balance() gives a slower replica less, one that costs more than it gives nothing", () => {
    const cost = (each, fixed = 0, blocks = false) => ({ fixed, each, blocks });
    assert.deepEqual(balance([cost(1), cost(1)], 64), [8, 8]);
    // Half as fast: a third of the batch.
    assert.deepEqual(balance([cost(1), cost(2)], 64), [11, 5]);
    // Behind a connection that takes longer than the whole batch here.
    assert.deepEqual(balance([cost(1), cost(1, 100)], 64), [16, 0]);
    // Two on the host's one thread gain nothing from each other.
    const host = balance([cost(1, 0, true), cost(2, 0, true)], 64);
    assert.equal(host[0], 16);
    // The best of every division, on random cases.
    const random = new Random(3, "balance");
    for (let round = 0; round < 60; round++) {
        const costs = [0, 1, 2].map(() => cost(0.1 + random.uniform(), 20 * random.uniform() * (random.uniform() < 0.5 ? 1 : 0), random.uniform() < 0.3));
        let best = Infinity;
        for (let a = 0; a <= PARTS; a++) {
            for (let b = 0; a + b <= PARTS; b++) {
                best = Math.min(best, stepTime(costs, [a, b, PARTS - a - b].map((parts) => parts * 4)));
            }
        }
        const found = balance(costs, 64);
        assert.equal(found.reduce((sum, parts) => sum + parts, 0), PARTS);
        assert.ok(stepTime(costs, found.map((parts) => parts * 4)) <= best * 1.0001, `round ${round}`);
    }
});

test("SpeedShares tries a division again that a busy moment made look slow, ever more rarely", () => {
    // Two replicas, the second half as fast: alone the first takes 32 ms for a batch of 32.
    const costs = [0.001, 0.002];
    const shares = new SpeedShares([false, false]);
    let tried = [];
    // Runs steps; while `busy`, a step that both compute takes ten times as long.
    const run = (steps, busy) => {
        for (let step = 0; step < steps; step++) {
            const { sizes, alone } = shares.next(32);
            const seconds = sizes.map((size, index) => size * costs[index]);
            const together = sizes[1] > 0 && !alone;
            tried.push(together);
            shares.record(32, sizes, alone ? seconds.map((each, index) => (sizes[index] > 0 ? each : null)) : [null, null], Math.max(...seconds) * (busy && together ? 10 : 1));
        }
    };
    run(12, true);
    assert.deepEqual(shares.report().shares, [1, 0]);
    tried = [];
    run(1000, true);
    assert.deepEqual(shares.report().shares, [1, 0], "still busy");
    assert.equal(tried.filter(Boolean).length, 3, "tried for three steps after 400, and next after 800 more");
    run(1000, false);
    assert.equal(shares.report().measuring, false);
    const [, slow] = shares.report().shares;
    assert.ok(slow > 0.24 && slow < 0.44, `the slow one's share is ${slow}`);
});

test("SpeedShares in groups: those of equal shares, measured at their one size, then given whole by speed; no move", () => {
    // Two replicas, the second four times slower: a group of 16 takes 16 and 64 ms.
    const costs = [0.001, 0.004];
    const shares = new SpeedShares([false, false], () => 0, true);
    const seen = [];
    for (let step = 0; step < 6; step++) {
        const { sizes, groups, alone } = shares.next(32);
        seen.push(groups.map(({ replica, size }) => `${replica}:${size}`).join(" "));
        const seconds = sizes.map((size, index) => size * costs[index]);
        shares.record(32, sizes, alone ? seconds.map((each, index) => (sizes[index] > 0 ? each : null)) : [null, null], Math.max(...seconds));
    }
    // Three steps measure, each replica on its group; then the fast one computes both.
    assert.deepEqual(seen, ["0:16 1:16", "0:16 1:16", "0:16 1:16", "0:16 0:16", "0:16 0:16", "0:16 0:16"]);
    assert.deepEqual(shares.report(), { "shares": [1, 0], "costs": [{ "fixed": 0, "each": 0.001 }, { "fixed": 0, "each": 0.004 }], "measuring": false });
    assert.equal(shares.move, null);
    // Another batch size: the groups of equal shares of it.
    assert.deepEqual(shares.next(33).groups, [{ "replica": 0, "size": 17 }, { "replica": 0, "size": 16 }]);
});
