// The compiler's simplification of casts back (src/core/compiler/program/simplify.js castBack()):
// a value cast to a float that holds all its values and cast back, maybe through a transpose or
// reshape between, is the value itself or its own transpose or reshape; exactly, as the
// interpreter gives it, NaN, the infinities and -0 too. Where the wider dtype does not hold every
// value, or the cast goes elsewhere, the casts stay.

import assert from "node:assert/strict";
import { test } from "node:test";
import "../../../src/index.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { compareWithInterpreter, CPU, newGraph } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "test-casts" });

test("a 16-bit float cast to float32 and back is itself, through a transpose or a reshape too", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2], "bfloat16");
    const h = ops.input("h", [2, 3], "float16");
    const wide = (value) => ops.cast(value, "float32");
    const back = [
        ops.cast(wide(x), "bfloat16"),
        ops.cast(ops.transpose(wide(x)), "bfloat16"),
        ops.cast(ops.reshape(wide(x), [BATCH, 1, 2]), "bfloat16"),
        ops.cast(ops.cast(h, "float64"), "float16")
    ];
    const program = buildProgram(graph, { "fetches": back });
    assert.deepEqual(program.instructions.map((instruction) => instruction.op).sort(), ["reshape", "transpose"], "the transpose and reshape of the values themselves");

    // Not back where it does not hold every value: int32 in float32, float32 through float16, or
    // a cast to another dtype.
    const kept = [
        ops.cast(ops.cast(ops.input("i", [2], "int32"), "float32"), "int32"),
        ops.cast(ops.cast(ops.input("f", [2]), "float16"), "float32"),
        ops.cast(ops.transpose(wide(x)), "float16")
    ];
    assert.equal(buildProgram(graph, { "fetches": kept }).instructions.length, 7);

    const feeds = {
        "x": [[-0, 1.5, NaN, -Infinity, 3.140625, 1e30], [3, 2], "bfloat16"],
        "h": [[-0, 0.5, NaN, Infinity, 65504, -2.5], [2, 3], "float16"],
        "i": [[16777217, -3], [2], "int32"],
        "f": [[1.0001, 70000], [2]]
    };
    compareWithInterpreter(graph, { "fetches": [...back, ...kept] }, feeds, { "backend": CPU.name, device });
});
