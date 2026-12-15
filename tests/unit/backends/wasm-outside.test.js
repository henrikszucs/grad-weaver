// A "wasm" device beyond what one WebAssembly memory holds at all: a value larger than a memory
// has a buffer of its own outside the memories (src/backend/wasm/outside.js), and a kernel in
// WebAssembly whose operands cannot be in one memory (one of them is such a value, or they are
// more than a memory together) is computed by the "js" kernel of its op, or the "js" generator's
// code, which read typed arrays wherever they are (together.js). The tests give devices memories
// of one page, so that small models have such values: their results are those of a device of one
// memory, bit for bit, on one thread and on several. And the pool posts typed arrays of 4 GiB to
// its workers as their parts (src/backend/cpu/threads/wide.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import { MessageChannel } from "node:worker_threads";
import gw from "../../../src/index.js";
import { splitEveryJob } from "../../../src/backend/cpu/threads/run.js";
import { setWaiting } from "../../../src/backend/cpu/threads/start.js";
import { posted, received } from "../../../src/backend/cpu/threads/wide.js";
import { getResource } from "../../../src/backend/registry.js";
import { WasmMemories } from "../../../src/backend/wasm/memories.js";
import { MOST_ELEMENTS, OutsideValues } from "../../../src/backend/wasm/outside.js";
import { APART, MOVED, together } from "../../../src/backend/wasm/together.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { imageModel, imageSample, textModel, textSample, trained, withPages } from "./wasm-memory-models.js";

const PAGE = 65536;

test("a region larger than a memory is a buffer of its own, which no kernel in WebAssembly is given", async () => {
    for (const shared of [false, true]) {
        const memories = await withPages(4, () => new WasmMemories({ shared }));
        assert.equal(memories.scattered, false);
        const inside = memories.allocate(4 * PAGE);
        const large = memories.allocate(4 * PAGE + 4);
        assert.deepEqual([inside.memory.id, large.memory.id, memories.count], [0, -1, 1]);
        assert.equal(memories.scattered, true);
        assert.equal(memories.allocatedBytes, 8 * PAGE + 4);
        const [a, b] = [memories.arrayOf(inside, Float32Array), memories.arrayOf(large, Float32Array)];
        assert.equal(b.length, PAGE + 1);
        assert.equal(b.buffer instanceof SharedArrayBuffer, shared);
        assert.ok(memories.outside(b.buffer) && !memories.outside(a.buffer) && memories.of(b.buffer) === null);
        // Operands with such a value among them stay where they are, and nothing is copied.
        const before = { ...MOVED };
        assert.equal(together(memories, [a], [b]), APART);
        assert.equal(together(memories, [b], [b]), APART);
        assert.deepEqual([MOVED.calls, MOVED.bytes, MOVED.apart], [before.calls, before.bytes, before.apart + 2]);
        assert.equal(memories.free(large), true);
        assert.equal(memories.free(large), false);
        assert.equal(memories.allocatedBytes, 4 * PAGE);
    }
    // A value of 2^31 elements or more is refused: some kernels' indices are 32 bits.
    const outside = new OutsideValues(false);
    const region = outside.allocate(64);
    assert.throws(() => outside.arrayOf(region, Uint8Array, MOST_ELEMENTS + 1), (error) => error instanceof RangeError && /One value of 2147483648 elements is more than a "wasm" resource computes outside its WebAssembly memories/.test(error.message));
});

test("the memory apart is let go once a step has not used it, on a device of one thread", async () => {
    const memories = await withPages(8, () => new WasmMemories());
    const regions = [7 * PAGE, PAGE, 7 * PAGE].map((bytes) => memories.allocate(bytes));
    // Three pages of each full memory, as arrays of now (a memory that grew has new ones).
    const parts = () => [regions[0], regions[2]].map((region) => memories.arrayOf(region, Uint8Array, 3 * PAGE));
    const [smallA, smallB] = parts();
    const moved = together(memories, [smallA], [smallB]);
    const apart = memories.of(moved.of(smallA).buffer);
    assert.ok(apart.id >= 2, "neither full memory lends room in the middle of a step");
    moved.finish();
    assert.equal(memories.settle(), -1, "used by the step before");
    assert.equal(memories.settle(), apart.id, "a step went by without it");
    assert.equal(memories.settle(), -1);
    // Needed again, it is made again.
    const [nextA, nextB] = parts();
    const again = together(memories, [nextA], [nextB]);
    assert.ok(memories.of(again.of(nextA).buffer).id > apart.id);
    again.finish();
});

// A resource of `threads` threads whose memories hold one page, 64 KiB: a batch of 16 makes values
// larger than that (the image model's first convolution: 73 KiB; the language model's hidden
// layer: 98 KiB). Its threads share every job, however small.
async function tinyMemories(threads, waiting) {
    setWaiting(waiting);
    try {
        const resource = await withPages(1, () => gw.backend.addResource({ "backend": "wasm", "options": { threads } }));
        if (threads > 1) {
            splitEveryJob(getResource(resource).device.pool);
        }
        return resource;
    } finally {
        setWaiting(null);
    }
}

for (const [threads, waiting] of [[1, null], [3, null], [3, "async"]]) {
    test(`models with values larger than a memory train and predict as in one memory, bit for bit, on ${threads} thread${threads === 1 ? "" : "s"}${waiting === null ? "" : " waited for asynchronously"}`, async () => {
        const one = await gw.backend.addResource({ "backend": "wasm", "options": { threads } });
        const tiny = await tinyMemories(threads, waiting);
        try {
            for (const [name, create, sample] of [["an image model", imageModel, imageSample], ["a language model", textModel, textSample]]) {
                const expected = await trained(create, sample, one, 16);
                const before = { ...MOVED };
                const actual = await trained(create, sample, tiny, 16);
                assert.ok(MOVED.apart > before.apart, `${name}: kernels' operands could not be in one memory`);
                assert.ok(MOVED.calls > before.calls, `${name}: and others were brought together`);
                assert.equal(actual.length, expected.length);
                expected.forEach(([key, values], index) => assertSameValues(actual[index][1], values, `${name}, ${key}`));
            }
            assert.ok(getResource(tiny).device.memoryCount >= 2 && !getResource(tiny).device.inOneMemory);
            assert.ok(getResource(one).device.inOneMemory);
        } finally {
            await gw.backend.removeResource(one);
            await gw.backend.removeResource(tiny);
        }
    });
}

test("a typed array of 4 GiB, or from 4 GiB on in its buffer, reaches a worker as it is", async (context) => {
    let buffer;
    try {
        buffer = new SharedArrayBuffer(2 ** 32 + PAGE);
    } catch {
        context.skip("this machine gives no SharedArrayBuffer of 4 GiB");
        return;
    }
    const whole = new Uint8Array(buffer);
    const late = new Float32Array(buffer, 2 ** 32 + 64, 16);
    const early = new Float32Array(buffer, 128, 16);
    late[3] = 7;
    const job = { "a": whole, "list": [late, early], "nested": { "b": late, "rows": 3, "name": "x", "none": null }, "ranges": [[8, 0, 16]] };
    const narrow = { "a": early, "list": [early], "ranges": [[1, 2]] };
    assert.equal(posted(narrow), narrow, "a job without such arrays is posted as it is");
    assert.equal(received(narrow), narrow);
    const sent = posted(job);
    assert.ok(sent !== job && sent.list[1] === early && !ArrayBuffer.isView(sent.a) && !ArrayBuffer.isView(sent.nested.b));
    const { port1, port2 } = new MessageChannel();
    const arrived = await new Promise((resolve) => {
        port2.once("message", resolve);
        port1.postMessage({ sent, "plain": { late } });
    });
    port1.close();
    const got = received(arrived.sent);
    assert.deepEqual([got.a.constructor, got.a.byteLength, got.list[0].byteOffset, got.list[0].length, got.nested.b[3], got.list[1].byteOffset], [Uint8Array, 2 ** 32 + PAGE, 2 ** 32 + 64, 16, 7, 128]);
    assert.deepEqual([got.nested.rows, got.nested.name, got.nested.none, got.ranges], [3, "x", null, [[8, 0, 16]]]);
    assert.equal(got.a.buffer, got.list[0].buffer);
    // What the parts are for: posted as it is, V8 keeps 32 bits of the view's offset.
    context.diagnostic(`a view at 4 GiB + 64 posted as it is arrives at ${arrived.plain.late.byteOffset}`);
});
