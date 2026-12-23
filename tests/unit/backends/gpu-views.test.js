// Values read through views of slices in the GPU backends' generated kernels
// (src/backend/webgpu/wgsl/group-inputs.js, viewIndex() of indexing.js), without a GPU: where an
// element of a value read through a view is in the view's source, as the WGSL expression works it
// out and as coordinates give it; and the shader of a group that reads through views, as "vulkan"
// compiles it and "cuda" writes it as PTX. The GPU cases (tests/cases/webgpu/elementwise.js) run them.

import assert from "node:assert/strict";
import { test } from "node:test";
import "../../../src/index.js";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { elementwiseShader as vulkanShader } from "../../../src/backend/vulkan/kernels/elementwise.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { elementwiseShader } from "../../../src/backend/webgpu/wgsl/elementwise.js";
import { viewIndex } from "../../../src/backend/webgpu/wgsl/indexing.js";
import { Random } from "../../../src/core/random.js";
import { stridesOf } from "../../../src/ops/reference/util.js";

// An RTX 3090's target on "cuda", which "vulkan"'s compiler takes too.
const TARGET = targetOf({ "capability": [8, 6], "warpSize": 32, "sharedPerBlock": 49152, "multiprocessors": 82, "maxThreadsPerBlock": 1024 }, "9.5");

// A WGSL expression of u32s at i, by BigInt's arithmetic, whose division truncates as u32's does.
const evaluate = (expression, i) => Number(new Function("i", `return ${expression.replace(/\b(\d+)u\b/g, "$1n")};`)(BigInt(i)));

// Where element `index` of a chain's last value is in its source, by coordinates.
function offsetOf(index, chain, shapes) {
    let at = index;
    for (const { op, inputs, output, attrs } of [...chain].reverse()) {
        if (op === "slice") {
            const [from, to] = [shapes[inputs[0]], shapes[output]];
            const coordinates = to.map((_, d) => Math.floor(at / stridesOf(to)[d]) % to[d]);
            coordinates[attrs.axis < 0 ? attrs.axis + from.length : attrs.axis] += attrs.start;
            at = coordinates.reduce((sum, coordinate, d) => sum + coordinate * stridesOf(from)[d], 0);
        }
    }
    return at;
}

// A chain from value 0 of `shapes[0]`: each step [op, attrs, shape of its result].
function chainOf(source, steps) {
    const shapes = [source];
    const chain = steps.map(([op, attrs, shape], position) => {
        shapes.push(shape);
        return { op, attrs, "inputs": [position], "output": position + 1 };
    });
    return { chain, shapes };
}

test("an element read through a view is where coordinates put it in the source: slices along any axis, reshapes, slices of slices", () => {
    const random = new Random(7, "views");
    const cases = [
        chainOf([3, 5, 7], [["slice", { "axis": 1, "start": 2, "size": 2 }, [3, 2, 7]], ["reshape", {}, [6, 7]], ["slice", { "axis": -1, "start": 3, "size": 4 }, [6, 4]]]),
        chainOf([4, 16], [["slice", { "axis": -1, "start": 12, "size": 4 }, [4, 4]]]),
        chainOf([2, 6, 12], [["slice", { "axis": 1, "start": 5, "size": 1 }, [2, 1, 12]], ["reshape", {}, [2, 12]]]),
        chainOf([5, 3], [["slice", { "axis": 0, "start": 1, "size": 3 }, [3, 3]], ["slice", { "axis": 0, "start": 2, "size": 1 }, [1, 3]]]),
        chainOf([1, 1, 9], [["slice", { "axis": 2, "start": 8, "size": 1 }, [1, 1, 1]]])
    ];
    for (const { chain, shapes } of cases) {
        const expression = viewIndex("i", { chain }, shapes);
        const count = shapes.at(-1).reduce((a, b) => a * b, 1);
        for (let index = 0; index < count; index++) {
            assert.equal(evaluate(expression, index), offsetOf(index, chain, shapes), `${expression} at ${index}`);
        }
        // Through a broadcast index, as a group reads a value of fewer elements than its result.
        const index = random.below(count);
        assert.equal(evaluate(viewIndex(`(i % ${count}u)`, { chain }, shapes), index + 2 * count), offsetOf(index, chain, shapes));
    }
});

test("a group that reads a step of a sequence and gates through views compiles for \"vulkan\" and \"cuda\", and binds each source once", () => {
    // Values: 0 the sequence, 1 a step of it, 2 that step reshaped, 3 the state's product, 4 the sum
    // (another group's), 5 and 6 two gates of it, 7 the result.
    const f32 = (shape) => ({ shape, "dtype": "float32" });
    const values = [f32([4, 6, 16]), f32([4, 1, 16]), f32([4, 16]), f32([4, 16]), f32([4, 16]), f32([4, 8]), f32([4, 8]), f32([4, 8])];
    const slice = (input, output, axis, start, size) => ({ "op": "slice", "attrs": { axis, start, size }, "inputs": [input], output });
    const group = {
        "members": [{ "op": "add", "inputs": [2, 3], "output": 4, "attrs": {} }],
        "inputs": [0, 3],
        "outputs": [4],
        "views": new Map([[2, { "source": 0, "chain": [slice(0, 1, 1, 5, 1), { "op": "reshape", "attrs": { "shape": [4, 16] }, "inputs": [1], "output": 2 }] }]])
    };
    const gates = {
        "members": [{ "op": "mul", "inputs": [5, 6], "output": 7, "attrs": {} }],
        "inputs": [4],
        "outputs": [7],
        "views": new Map([[5, { "source": 4, "chain": [slice(4, 5, -1, 0, 8)] }], [6, { "source": 4, "chain": [slice(4, 6, -1, 8, 8)] }]])
    };
    const shapes = values.map((value) => value.shape);
    for (const unit of [group, gates]) {
        const { source } = vulkanShader(unit, values, shapes, TARGET);
        assert.equal((source.match(/var<storage, read> input/g) ?? []).length, unit.inputs.length, "a binding of each input");
        assert.match(source, /let w0 = /);
        writePtx(compileWgsl(source, TARGET).words, TARGET);
        assert.equal(elementwiseShader(unit, values, shapes, { "f16": false, "maxWorkgroups": 65535 }).source.match(/let w\d = /g).length, unit.views.size);
    }
    assert.match(vulkanShader(gates, values, shapes, TARGET).source, /input0\[\(i \/ 8u\) \* 16u \+ \(i % 8u\) \+ 8u\]/, "the second gate, 8 values on");
});
