// The protobuf codec (src/formats/protobuf/): messages written and read back field by field, varints
// of every size (a negative int64 as ten bytes, as protobuf writes one), fixed widths, strings,
// packed numbers and nested messages; and a damaged message refused where a field goes past it.

import assert from "node:assert/strict";
import { test } from "node:test";
import { protobuf } from "../../../src/formats/index.js";

const { bytesField, bytesOf, fieldsOf, float32, float64, message, packed, packedOf, partsOf, signed64, string, textOf, varint } = protobuf;

test("a message reads back as its fields were written", () => {
    const inner = message(varint(1, 7), string(2, "naïve"));
    const bytes = bytesOf(message(
        varint(1, 0), varint(2, 300), varint(3, -1), varint(4, 2n ** 60n), varint(5, true),
        float32(6, 1.5), float64(7, -0.1), string(8, "x"), packed(9, [1, 128, 2 ** 40]),
        bytesField(10, inner), bytesField(11, Uint8Array.of(1, 2, 3))
    ));
    const fields = fieldsOf(bytes);
    assert.deepEqual(fields.map(({ field, wire }) => [field, wire]), [[1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 5], [7, 1], [8, 2], [9, 2], [10, 2], [11, 2]]);
    const view = new DataView(bytes.buffer);
    assert.deepEqual([fields[0].value, fields[1].value, signed64(fields[2].value), fields[3].value, fields[4].value], [0, 300, -1, 2n ** 60n, 1]);
    assert.equal(view.getFloat32(fields[5].value, true), 1.5);
    assert.equal(view.getFloat64(fields[6].value, true), -0.1);
    assert.equal(textOf(bytes, fields[7].value), "x");
    assert.deepEqual(packedOf(bytes, fields[8].value), [1, 128, 2 ** 40]);
    const nested = fieldsOf(bytes, fields[9].value.start, fields[9].value.end);
    assert.deepEqual([nested[0].value, textOf(bytes, nested[1].value)], [7, "naïve"]);
    assert.deepEqual(Array.from(bytes.subarray(fields[10].value.start, fields[10].value.end)), [1, 2, 3]);
    // A negative int64 takes ten bytes, as protobuf writes it.
    assert.equal(bytesOf(varint(1, -1)).length, 11);
    // In chunks, the same bytes.
    const chunks = [...partsOf(message(bytesField(1, new Uint8Array(10)), bytesField(2, new Uint8Array(10))), 8)];
    assert.ok(chunks.length > 1);
    assert.deepEqual(new Uint8Array(chunks.flatMap((chunk) => [...chunk])), bytesOf(message(bytesField(1, new Uint8Array(10)), bytesField(2, new Uint8Array(10)))));
});

test("a damaged message is refused where a field goes past its end", () => {
    const bytes = bytesOf(message(string(1, "hello"), varint(2, 300)));
    assert.throws(() => fieldsOf(bytes.slice(0, 4)), /field 1 is 5 bytes long, past its message's end/);
    assert.throws(() => fieldsOf(bytes.slice(0, bytes.length - 1)), /a varint goes past its message's end/);
    assert.throws(() => fieldsOf(Uint8Array.of(0x0b)), /wire type 3, which is not read/);
    assert.throws(() => fieldsOf(new Uint8Array(12).fill(0xff)), /a varint is longer than 10 bytes/);
});
