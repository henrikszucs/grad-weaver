// The pickle reader and writer (src/formats/pickle/): what Python's pickle module writes, of every
// protocol, read as values with nothing called; hostile pickles (a GLOBAL of os.system called by
// REDUCE, a memo shared a thousand times over twenty levels, a cycle, MARKs nested past the limit,
// damaged and truncated ones) read in time linear in their bytes or refused; and round trips
// through the writer.

import assert from "node:assert/strict";
import { test } from "node:test";
import { MARK_LIMIT, PickleCall, PickleGlobal, PicklePersistent, PickleTuple, readPickle, writePickle } from "../../../src/formats/pickle/index.js";
import { BYTES_PICKLE, bytesOf, PICKLES } from "./fixtures.js";

const bytes = (...values) => Uint8Array.from(values.flatMap((value) => (typeof value === "string" ? [...value].map((character) => character.charCodeAt(0)) : [value])));
const read = (data) => readPickle(data).value;

// The value of the fixtures: OrderedDict([("weight", (3, -7, 2**70, 0.5, "héllo", True, None)),
// ("bias", [shared, shared, {"k": 1.25}])]).
function checkFixture(value, protocol) {
    assert.ok(value instanceof PickleCall, `protocol ${protocol}: an OrderedDict is a call`);
    assert.equal(String(value.callee), "collections.OrderedDict");
    assert.deepEqual(value.entries.map(([key]) => key), ["weight", "bias"]);
    const [[, weight], [, bias]] = value.entries;
    assert.ok(weight instanceof PickleTuple);
    assert.deepEqual(weight.items, [3, -7, 2n ** 70n, 0.5, "héllo", true, null], `protocol ${protocol}`);
    assert.equal(bias[0], bias[1], `protocol ${protocol}: the shared list is one object`);
    assert.deepEqual(bias[0], [1, 2]);
    assert.deepEqual([...bias[2]], [["k", 1.25]]);
}

test("what Python writes in every protocol reads back as its values, with nothing called", () => {
    PICKLES.forEach((base64, protocol) => {
        const data = bytesOf(base64);
        const { value, end } = readPickle(data);
        assert.equal(end, data.length);
        checkFixture(value, protocol);
    });
    const [raw, set, frozen] = read(bytesOf(BYTES_PICKLE));
    assert.deepEqual([raw, [...set], [...frozen]], [Uint8Array.of(0, 1), [1, 2], [3]]);
});

test("a GLOBAL of os.system called by REDUCE is a record of the call, never made", () => {
    // Protocol 0: os.system("echo hi"), the classic.
    const value = read(bytes("cos\nsystem\n(S'echo hi'\ntR."));
    assert.ok(value instanceof PickleCall && value.callee instanceof PickleGlobal);
    assert.equal(String(value.callee), "os.system");
    assert.deepEqual(value.args, ["echo hi"]);
    // BUILD, NEWOBJ and INST make records too.
    const built = read(bytes(0x80, 2, "c__main__\nNet\n", 0x29, 0x81, 0x7d, "X", 1, 0, 0, 0, "a", 0x4b, 1, 0x73, 0x62, 0x2e));
    assert.ok(built instanceof PickleCall);
    assert.deepEqual([...built.state], [["a", 1]]);
    const inst = read(bytes("(I5\nisubprocess\nPopen\n."));
    assert.equal(String(inst.callee), "subprocess.Popen");
    assert.deepEqual(inst.args, [5]);
});

test("a memo shared a thousand times over twenty levels reads in time linear in its bytes", () => {
    // Level 0 is [1]; each level after is a list of a thousand references to the one before.
    const parts = [0x80, 2, 0x5d, 0x71, 0, 0x4b, 1, 0x61];
    for (let level = 1; level <= 20; level++) {
        parts.push(0x5d, 0x71, level, 0x28);
        for (let index = 0; index < 1000; index++) {
            parts.push(0x68, level - 1);
        }
        parts.push(0x65);
    }
    parts.push(0x2e);
    const start = performance.now();
    let value = read(Uint8Array.from(parts));
    assert.ok(performance.now() - start < 1000, "no tree of 1000^20 nodes is made");
    for (let level = 20; level > 0; level--) {
        assert.equal(value.length, 1000);
        assert.equal(value[0], value[999], "references, not copies");
        value = value[0];
    }
    assert.deepEqual(value, [1]);
});

test("a cycle is a cycle of references", () => {
    // A list that holds itself, and a dict that holds a list that holds the dict.
    const list = read(bytes(0x80, 2, 0x5d, 0x71, 0, 0x28, 0x68, 0, 0x65, 0x2e));
    assert.equal(list[0], list);
    const dict = read(bytes(0x80, 2, 0x7d, 0x71, 0, 0x8c, 1, "x", 0x5d, 0x68, 0, 0x61, 0x73, 0x2e));
    assert.equal(dict.get("x")[0], dict);
});

test("damaged, truncated and hostile pickles are refused, saying why", () => {
    const cases = [
        [bytes(0x80, 2, 0x4b), /The pickle ends in BININT1; it is truncated/],
        [bytes(0x80, 2, 0x5d), /The pickle ends in its opcodes; it is truncated/],
        [bytes(0x80, 6, 0x4e, 0x2e), /protocol 6; protocols 0 to 5 are read/],
        [bytes(0x80, 2, 0xff), /opcode 0xff at byte 2, which no protocol has/],
        [bytes(0x80, 2, 0x68, 3, 0x2e), /memo entry 3, which it never stored/],
        [bytes(0x80, 2, 0x2e), /STOP finds nothing on the stack/],
        [bytes(0x80, 2, 0x65, 0x2e), /APPENDS finds no MARK/],
        [bytes(0x80, 2, 0x4b, 1, 0x28, 0x4b, 2, 0x65, 0x2e), /APPENDS adds to a number/],
        [bytes(0x80, 2, 0x7d, 0x28, 0x4b, 1, 0x75, 0x2e), /SETITEMS has a key without a value/],
        [bytes(0x80, 2, 0x5d, 0x4e, 0x62, 0x2e), /BUILD sets the state of a Array/],
        [bytes("T", 0xff, 0xff, 0xff, 0xff, "."), /BINSTRING has a negative length/],
        [bytes(0x80, 5, 0x97, 0x2e), /out-of-band buffers/],
        [bytes("I1x\n."), /INT is not an integer/],
        [bytes("S'open\n."), /STRING is not in quotes/],
        [bytes(0x80, 4, 0x8d, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0x2e), /The pickle ends in BINUNICODE8; it is truncated/]
    ];
    for (const [data, message] of cases) {
        assert.throws(() => read(data), message, String(message));
    }
    const marks = new Uint8Array(MARK_LIMIT + 3).fill(0x28);
    assert.throws(() => read(marks), /opens more than 10000 MARKs at once/);
});

test("two pickles one after another, as PyTorch's files before version 1.6 hold them", () => {
    const data = new Uint8Array([...writePickle(119547037146038801333356n), ...writePickle([1, "two"])]);
    const first = readPickle(data);
    assert.equal(first.value, 119547037146038801333356n);
    assert.deepEqual(readPickle(data, { "offset": first.end }).value, [1, "two"]);
});

test("the writer's pickles read back as they were written, sharing and all", () => {
    const shared = [1.5, -0, NaN];
    const call = new PickleCall(new PickleGlobal("torch._utils", "_rebuild_tensor_v2"), [new PicklePersistent(new PickleTuple(["storage", "0"])), 0, new PickleTuple([2, 3])]);
    call.state = new Map([["note", true]]);
    const value = new PickleCall(new PickleGlobal("collections", "OrderedDict"), []);
    value.entries.push(["a", call], ["b", shared], ["c", shared], ["d", new PickleTuple([1, 2, 3, 4, 2 ** 40, -(2 ** 33), 70000, -1])], ["e", null]);
    const back = read(writePickle(value));
    assert.equal(String(back.callee), "collections.OrderedDict");
    const entries = new Map(back.entries);
    assert.equal(String(entries.get("a").callee), "torch._utils._rebuild_tensor_v2");
    assert.ok(entries.get("a").args[0] instanceof PicklePersistent);
    assert.deepEqual(entries.get("a").args[0].id.items, ["storage", "0"]);
    assert.deepEqual([...entries.get("a").state], [["note", true]]);
    assert.equal(entries.get("b"), entries.get("c"));
    assert.ok(Object.is(entries.get("b")[1], -0) && Number.isNaN(entries.get("b")[2]));
    assert.deepEqual(entries.get("d").items, [1, 2, 3, 4, 2 ** 40, -(2 ** 33), 70000, -1]);
    const long = Array.from({ "length": 2500 }, (_, index) => index);
    assert.deepEqual(read(writePickle(long)), long, "in batches of APPENDS");
    const cyclic = [];
    cyclic.push(cyclic);
    const again = read(writePickle(cyclic));
    assert.equal(again[0], again);
    assert.throws(() => writePickle(Uint8Array.of(1)), /protocol 2 is written of None/);
    assert.throws(() => writePickle(new PickleCall(new PickleGlobal("a", "b"), [], new Map())), /keyword arguments needs protocol 4/);
});
