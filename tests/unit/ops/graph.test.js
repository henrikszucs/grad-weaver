import assert from "node:assert/strict";
import { test } from "node:test";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { BATCH, batchTimes } from "../../../src/core/graph/batch.js";
import { fusesWell, oneOp } from "../../../src/ops/definitions/composite/attention.js";
import { defineOp, getOp, listOps } from "../../../src/ops/registry.js";
import { hasReferenceKernel } from "../../../src/ops/reference/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { newGraph } from "../../helpers/helpers.js";

// Ops the interpreter handles itself.
const STATE_OPS = ["input", "constant", "read", "assign"];

// The op set that milestone 1 promises (docs/plans/2026-11-27-core-architecture.md).
const MILESTONE_OPS = [
    "stopGradient",
    "constant", "read", "assign", "dim", "cast", "reshape", "transpose", "broadcastTo", "matmul",
    "add", "sub", "mul", "div", "neg", "abs", "sqrt", "exp", "log", "relu", "greater", "select",
    "reduceSum", "reduceMean"
];

test("every op of the milestone is defined; each has a reference kernel or else a decomposition", () => {
    const defined = listOps().map((op) => op.name);
    for (const name of MILESTONE_OPS) {
        assert.ok(defined.includes(name), `op "${name}" is not defined`);
    }
    // A primitive op has a reference kernel. A composite op has a decomposition and no reference
    // kernel: its decomposition is the reference, so that lowering it changes no result.
    for (const op of listOps().filter((each) => !STATE_OPS.includes(each.name))) {
        assert.notEqual(hasReferenceKernel(op.name), op.decompose !== null, `op "${op.name}" needs a reference kernel or else a decomposition`);
    }
});

test("the builder has a method for every op", () => {
    const { ops } = newGraph();
    for (const op of listOps()) {
        assert.equal(typeof ops[op.name], "function", `ops.${op.name}`);
    }
});

test("op definitions are validated", () => {
    assert.throws(() => defineOp({ "name": "add", "shape": () => [], "dtype": () => "float32" }), /already defined/);
    assert.throws(() => defineOp({ "name": "noRules" }), /"shape" and "dtype" rules are required/);
    assert.throws(() => defineOp({
        "name": "badAttribute",
        "attrs": { "x": { "type": "matrix" } },
        "shape": () => [],
        "dtype": () => "float32"
    }), /unknown type "matrix"/);
    assert.throws(() => getOp("doesNotExist"), /Unknown op/);
    assert.throws(() => getOp("add", 99), /no version 99/);
});

test("nodes record op, version, inputs and attributes", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const y = ops.reduceSum(x, [1], true);

    assert.equal(graph.nodes.length, 2);
    const node = y.node;
    assert.equal(node.op, "reduceSum");
    assert.equal(node.version, 1);
    assert.deepEqual(node.inputs, [x]);
    assert.deepEqual(node.attrs, { "axes": [1], "keepDims": true });
    assert.deepEqual(y.shape, [BATCH, 1]);
    assert.equal(y.dtype, "float32");
    assert.throws(() => {
        node.op = "changed";
    }, TypeError);
});

test("the batch dimension is carried through shape rules", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const weights = graph.addVariable("weights", [4, 2]);
    const bias = graph.addVariable("bias", [2]);

    const product = ops.matmul(x, ops.read(weights));
    assert.deepEqual(product.shape, [BATCH, 2]);
    assert.deepEqual(ops.add(product, ops.read(bias)).shape, [BATCH, 2]);
    assert.deepEqual(ops.transpose(product).shape, [2, BATCH]);
    assert.deepEqual(ops.reshape(x, [BATCH, 2, 2]).shape, [BATCH, 2, 2]);
    assert.deepEqual(ops.reduceMean(x, [1]).shape, [BATCH]);
    assert.deepEqual(ops.reduceMean(x).shape, []);
    assert.deepEqual(ops.dim(x, 0).shape, []);
    assert.equal(ops.dim(x, 0).dtype, "int32");
    assert.deepEqual(ops.broadcastTo(ops.read(bias), [BATCH, 2]).shape, [BATCH, 2]);
});

test("matmul applies a matrix to the last axis, or multiplies batches of matrices", () => {
    const { ops } = newGraph();
    const sequence = ops.input("sequence", [BATCH, 5, 4]);
    const weights = ops.input("weights", [4, 3]);
    // A matrix applied to the last axis: the leading dimensions are more rows.
    assert.deepEqual(ops.matmul(sequence, weights).shape, [BATCH, 5, 3]);
    assert.deepEqual(ops.matmul(ops.input("middle", [2, BATCH, 4]), weights).shape, [2, BATCH, 3]);
    // A batch of products, per sample and head, as attention needs.
    const queries = ops.input("queries", [BATCH, 2, 5, 4]);
    const keys = ops.input("keys", [BATCH, 2, 4, 6]);
    assert.deepEqual(ops.matmul(queries, keys).shape, [BATCH, 2, 5, 6]);
    assert.deepEqual(ops.matmul(ops.input("c", [3, 5, 4]), ops.input("d", [3, 4, 2])).shape, [3, 5, 2]);
    // The batch dimension may be the inner one there too.
    assert.deepEqual(ops.matmul(ops.input("e", [3, 5, BATCH]), ops.input("f", [3, BATCH, 2])).shape, [3, 5, 2]);

    assert.throws(() => ops.matmul(queries, ops.input("g", [BATCH, 3, 4, 6])), /same leading dimensions on both/);
    assert.throws(() => ops.matmul(weights, keys), /same leading dimensions on both/);
    assert.throws(() => ops.matmul(ops.input("vector", [4]), weights), /takes matrices, of two dimensions or more/);
    assert.throws(() => ops.matmul(sequence, ops.input("h", [5, 3])), /do not match: 4 columns against 5 rows/);
    assert.throws(() => ops.matmul(ops.input("i", [3, 5, 4]), ops.input("j", [3, 4, BATCH])), /batch dimension as the columns/);
    // quantizedMatmul stays a product of two matrices, and dense's kernel is one matrix.
    const codes = ops.input("codes", [BATCH, 5, 4], "int8");
    assert.throws(() => ops.quantizedMatmul(codes, ops.constant(1, []), ops.input("w8", [4, 3], "int8"), ops.constant(1, [])), /takes two matrices/);
    assert.deepEqual(ops.dense(sequence, weights, ops.input("bias", [3])).shape, [BATCH, 5, 3]);
    assert.throws(() => ops.dense(queries, keys, ops.input("bias6", [6])), /kernel of two dimensions/);
});

test("shape rules reject what cannot work", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const other = ops.input("other", [3, 5]);

    assert.throws(() => ops.add(x, other), /cannot be broadcast/);
    assert.throws(() => ops.matmul(x, other), /do not match: 4 columns against 3 rows/);
    assert.throws(() => ops.matmul(other, ops.input("wide", [5, BATCH])), /batch dimension as the columns/);
    assert.throws(() => ops.matmul(x, ops.transpose(x)), /batch dimension as the columns/);
    // The batch dimension may be the inner dimension of both, as weight gradients need.
    assert.deepEqual(ops.matmul(ops.transpose(x), x).shape, [4, 4]);
    assert.throws(() => ops.reshape(x, [8]), /batch dimension must stay/);
    assert.throws(() => ops.reshape(x, [BATCH, 3]), /number of elements differs/);
    assert.throws(() => ops.reshape(ops.transpose(x), [BATCH, 4]), /batch dimension must stay/);
    assert.throws(() => ops.transpose(x, [0, 0]), /each of the 2 dimensions once/);
    assert.throws(() => ops.broadcastTo(other, [5]), /Cannot broadcast/);
    assert.throws(() => ops.reduceSum(x, [2]), /out of range/);
    assert.throws(() => ops.reduceSum(x, [1, -1]), /same axis twice/);
    assert.throws(() => ops.dim(x, 5), /out of range/);
});

test("dtype rules", () => {
    const { ops } = newGraph();
    const floats = ops.input("floats", [2]);
    const ints = ops.input("ints", [2], "int32");
    const flags = ops.input("flags", [2], "bool");

    assert.equal(ops.add(ints, ints).dtype, "int32");
    assert.equal(ops.add(ints, floats).dtype, "float32");
    assert.equal(ops.add(flags, flags).dtype, "int32");
    assert.equal(ops.div(ints, ints).dtype, "float32");
    assert.equal(ops.sqrt(ints).dtype, "float32");
    assert.equal(ops.neg(ints).dtype, "int32");
    assert.equal(ops.greater(floats, ints).dtype, "bool");
    assert.equal(ops.cast(floats, "int32").dtype, "int32");
    assert.equal(ops.reduceSum(flags).dtype, "int32");
    assert.equal(ops.reduceMean(ints).dtype, "float32");
    assert.equal(ops.select(flags, ints, floats).dtype, "float32");
    assert.equal(ops.select(flags, flags, flags).dtype, "bool");
    assert.throws(() => ops.select(floats, ints, ints), /must be bool/);

    // Wider and narrower types keep their width.
    const doubles = ops.input("doubles", [2], "float64");
    const halves = ops.input("halves", [2], "float16");
    const bytes = ops.input("bytes", [2], "uint8");
    const small = ops.input("small", [2], "int8");
    assert.equal(ops.add(doubles, floats).dtype, "float64");
    assert.equal(ops.exp(halves).dtype, "float16");
    assert.equal(ops.reduceMean(doubles).dtype, "float64");
    assert.equal(ops.add(bytes, bytes).dtype, "uint8");
    assert.equal(ops.add(bytes, small).dtype, "int16");
    assert.equal(ops.div(bytes, bytes).dtype, "float32");
    assert.equal(ops.matmul(ops.reshape(bytes, [1, 2]), ops.reshape(doubles, [2, 1])).dtype, "float64");
});

test("plain numbers become constants with a fitting dtype", () => {
    const { ops } = newGraph();
    const floats = ops.input("floats", [2]);
    const ints = ops.input("ints", [2], "int32");

    assert.equal(ops.mul(floats, 2).dtype, "float32");
    assert.equal(ops.mul(ints, 2).dtype, "int32");
    assert.equal(ops.mul(ints, 0.5).dtype, "float32");
    assert.equal(ops.add(1, 2).dtype, "float32");
    // A negative number does not fit an unsigned tensor, so the result becomes a float.
    const bytes = ops.input("bytes", [2], "uint8");
    assert.equal(ops.mul(bytes, 2).dtype, "uint8");
    assert.equal(ops.mul(bytes, -1).dtype, "float32");
    const doubles = ops.input("doubles", [2], "float64");
    assert.equal(ops.mul(doubles, 0.5).dtype, "float64");
    assert.deepEqual(ops.mul(2, floats).shape, [2]);
    // Ops that do not take scalars say so.
    assert.throws(() => ops.matmul(floats, 2), /not a value of this graph/);
});

test("constants are copied and checked", () => {
    const { ops } = newGraph();
    const source = new Float32Array([1, 2, 3, 4]);
    const constant = ops.constant(source, [2, 2]);
    source[0] = 99;
    assert.equal(constant.node.attrs.value[0], 1);
    assert.equal(ops.constant(3).dtype, "float32");
    assert.deepEqual(ops.constant(3).shape, []);
    assert.equal(ops.constant(new Int32Array([1, 2])).dtype, "int32");
    assert.throws(() => ops.constant([1, 2, 3], [2]), /needs 2 values/);
    assert.throws(() => ops.constant("three"), /must be a number/);
});

test("the builder checks arguments and attributes", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    assert.throws(() => ops.add(x), /takes 2 input\(s\) \(a, b\), but got 1/);
    assert.throws(() => ops.neg(x, 1), /at most 1 argument/);
    assert.throws(() => ops.cast(x), /attribute "dtype" is required/);
    assert.throws(() => ops.cast(x, "float7"), /must be of type dtype/);
    assert.throws(() => graph.addNode("neg", [x], { "extra": 1 }), /no attribute "extra"/);
    assert.throws(() => ops.input("x", [2]), /already exists/);

    const elsewhere = newGraph();
    assert.throws(() => ops.neg(elsewhere.ops.input("y", [2])), /not a value of this graph/);
});

test("variables are declared once and assigned at most once", () => {
    const { graph, ops } = newGraph();
    const counter = graph.addVariable("counter", [], { "dtype": "int32", "trainable": false });
    assert.equal(counter.trainable, false);
    assert.throws(() => graph.addVariable("counter", []), /already exists/);
    assert.throws(() => ops.read({ "name": "counter" }), /Expected a variable/);

    // Two assignments to one variable may exist in a graph (one per kind of step), but
    // they cannot take effect in the same step.
    ops.assign(counter, ops.add(ops.read(counter), 1));
    ops.assign(counter, ops.read(counter));
    const [first, second] = graph.nodes.filter((node) => node.op === "assign");
    const variables = new VariableStore(graph);
    assert.throws(() => run(graph, { variables }), /assigned more than once in one step/);
    run(graph, { variables, "assign": [first] });
    run(graph, { variables, "assign": [second] });
    assert.equal(variables.get("counter").data[0], 1);
    assert.throws(() => run(graph, { variables, "assign": [graph.nodes[0]] }), /must be "assign" nodes/);

    const weights = graph.addVariable("weights", [2]);
    assert.throws(() => ops.assign(weights, ops.constant([1, 2, 3])), /has shape \[2\], but the assigned value has shape \[3\]/);
    assert.throws(() => ops.assign(weights, ops.constant(new Int32Array([1, 2]))), /has dtype float32/);
});

test("tanh is real like exp; maximum and minimum broadcast and promote, keeping bools", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const row = ops.input("row", [4]);
    assert.deepEqual(ops.tanh(x).shape, [BATCH, 4]);
    assert.equal(ops.tanh(x).dtype, "float32");
    assert.equal(ops.tanh(ops.input("half", [2], "float16")).dtype, "float16");
    assert.equal(ops.tanh(ops.input("double", [2], "float64")).dtype, "float64");
    assert.equal(ops.tanh(ops.input("narrow", [2], "fp8_e4m3")).dtype, "fp8_e4m3");
    assert.equal(ops.tanh(ops.input("ints", [2], "int32")).dtype, "float32");
    assert.equal(ops.tanh(ops.input("flags", [2], "bool")).dtype, "float32");
    assert.equal(getOp("tanh").elementwise, true);

    const flags = ops.input("moreFlags", [BATCH, 1], "bool");
    const small = ops.input("small", [4], "int8");
    const bytes = ops.input("bytes", [4], "uint8");
    for (const name of ["maximum", "minimum"]) {
        assert.deepEqual(ops[name](x, row).shape, [BATCH, 4], name);
        assert.deepEqual(ops[name](flags, row).shape, [BATCH, 4], name);
        assert.deepEqual(ops[name](x, 0).shape, [BATCH, 4], name);
        // The dtypes promote as for add, except that two bools stay bool: "or" and "and".
        assert.equal(ops[name](flags, flags).dtype, "bool", name);
        assert.equal(ops[name](flags, small).dtype, "int8", name);
        assert.equal(ops[name](small, bytes).dtype, "int16", name);
        assert.equal(ops[name](small, x).dtype, "float32", name);
        assert.equal(ops[name](ops.input(`${name}Narrow`, [4], "fp8_e4m3"), ops.input(`${name}Narrow2`, [4], "float8_e4m3_nan")).dtype, "fp8_e4m3", name);
        // A plain number takes the tensor's dtype where it fits.
        assert.equal(ops[name](bytes, 3).dtype, "uint8", name);
        assert.equal(ops[name](bytes, -1).dtype, "float32", name);
        assert.equal(getOp(name).elementwise, true, name);
        assert.throws(() => ops[name](x, ops.input(`${name}Wrong`, [3])), /cannot be broadcast/, name);
    }
});

test("the math ops: real functions give floats, rounding and the remainder keep the dtype, comparisons and tests give bools", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const row = ops.input("row", [4]);
    const half = ops.input("half", [4], "float16");
    const narrow = ops.input("narrow", [4], "fp8_e4m3");
    const small = ops.input("small", [4], "int8");
    const bytes = ops.input("bytes", [4], "uint8");
    const flags = ops.input("flags", [BATCH, 1], "bool");
    for (const name of ["sin", "cos", "erf", "log1p", "expm1", "reciprocal", "rsqrt", "softplus", "softsign", "elu", "selu", "hardSigmoid", "hardSilu", "mish", "logSigmoid", "gelu", "geluExact", "silu"]) {
        assert.deepEqual(ops[name](x).shape, [BATCH, 4], name);
        assert.equal(ops[name](x).dtype, "float32", name);
        assert.equal(ops[name](half).dtype, "float16", name);
        assert.equal(ops[name](narrow).dtype, "fp8_e4m3", name);
        assert.equal(ops[name](small).dtype, "float32", name);
        assert.equal(ops[name](flags).dtype, "float32", name);
        assert.equal(getOp(name).elementwise, true, name);
    }
    // pow is real, as division: a power of integers can be a fraction.
    assert.deepEqual(ops.pow(x, row).shape, [BATCH, 4]);
    assert.equal(ops.pow(small, 2).dtype, "float32");
    assert.equal(ops.pow(half, 2).dtype, "float16");
    assert.equal(ops.pow(half, ops.input("double", [4], "float64")).dtype, "float64");
    for (const name of ["floor", "ceil", "round", "trunc", "sign", "square"]) {
        assert.equal(ops[name](x).dtype, "float32", name);
        assert.equal(ops[name](small).dtype, "int8", name);
        assert.equal(ops[name](narrow).dtype, "fp8_e4m3", name);
        assert.equal(ops[name](flags).dtype, "int32", name);
    }
    assert.equal(ops.mod(small, bytes).dtype, "int16");
    assert.equal(ops.mod(bytes, 7).dtype, "uint8");
    assert.equal(ops.mod(x, small).dtype, "float32");
    assert.deepEqual(ops.mod(flags, row).shape, [BATCH, 4]);
    // clip promotes its three inputs; plain numbers take the dtype of x where it holds them.
    assert.equal(ops.clip(bytes, 1, 200).dtype, "uint8");
    assert.equal(ops.clip(bytes, -1, 200).dtype, "float32");
    assert.equal(ops.clip(small, bytes, bytes).dtype, "int16");
    assert.deepEqual(ops.clip(row, flags, 1).shape, [BATCH, 4]);
    for (const name of ["equal", "less", "lessEqual", "greaterEqual", "notEqual"]) {
        assert.equal(ops[name](small, x).dtype, "bool", name);
        assert.deepEqual(ops[name](flags, row).shape, [BATCH, 4], name);
        assert.throws(() => ops[name](x, ops.input(`${name}Wrong`, [3])), /cannot be broadcast/, name);
    }
    for (const name of ["isNaN", "isFinite"]) {
        assert.equal(ops[name](small).dtype, "bool", name);
        assert.deepEqual(ops[name](x).shape, [BATCH, 4], name);
    }
    // The logical ops take bools only.
    const more = ops.greater(x, row);
    for (const name of ["logicalAnd", "logicalOr", "logicalXor"]) {
        assert.equal(ops[name](more, flags).dtype, "bool", name);
        assert.deepEqual(ops[name](more, flags).shape, [BATCH, 4], name);
        assert.throws(() => ops[name](more, x), new RegExp(`The inputs of "${name}" must be bool, but they are bool, float32: compare or cast them first`), name);
    }
    assert.equal(ops.logicalNot(flags).dtype, "bool");
    assert.throws(() => ops.logicalNot(small), /The inputs of "logicalNot" must be bool, but they are int8/);
    // elu's alpha is an attribute.
    assert.equal(ops.elu(x, 0.5).node.attrs.alpha, 0.5);
    assert.equal(ops.elu(x).node.attrs.alpha, 1);
});

test("reduceMax keeps the dtype, and softmax, logSoftmax and sigmoid keep the shape", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    assert.deepEqual(ops.reduceMax(x, [1]).shape, [BATCH]);
    assert.deepEqual(ops.reduceMax(x, [-1], true).shape, [BATCH, 1]);
    assert.deepEqual(ops.reduceMax(x).shape, []);
    assert.equal(ops.reduceMax(ops.input("small", [3], "int8")).dtype, "int8");
    assert.equal(ops.reduceMax(ops.input("flags", [3], "bool")).dtype, "bool");
    assert.equal(ops.reduceMax(ops.input("narrow", [3], "fp8_e4m3")).dtype, "fp8_e4m3");
    assert.throws(() => ops.reduceMax(x, [2]), /out of range/);
    for (const made of [ops.softmax(x), ops.logSoftmax(x, 1), ops.sigmoid(x)]) {
        assert.deepEqual(made.shape, [BATCH, 4]);
        assert.equal(made.dtype, "float32");
    }
});

test("convolutions: shapes for valid and same padding and for strides, and their dtypes", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 7, 9, 3]);
    const kernel = ops.input("kernel", [3, 2, 3, 5]);
    assert.deepEqual(ops.conv2d(x, kernel).shape, [BATCH, 5, 8, 5]);
    assert.deepEqual(ops.conv2d(x, kernel, [2, 2]).shape, [BATCH, 3, 4, 5]);
    assert.deepEqual(ops.conv2d(x, kernel, [1, 1], "same").shape, [BATCH, 7, 9, 5]);
    assert.deepEqual(ops.conv2d(x, kernel, [2, 3], "same").shape, [BATCH, 4, 3, 5]);
    const y = ops.conv2d(x, kernel, [2, 2], "same");
    assert.deepEqual(y.shape, [BATCH, 4, 5, 5]);
    assert.deepEqual(ops.conv2dTranspose(y, kernel, [7, 9], [2, 2], "same").shape, [BATCH, 7, 9, 3]);
    assert.deepEqual(ops.conv2dKernelGradient(x, y, [3, 2], [2, 2], "same").shape, [3, 2, 3, 5]);
    assert.equal(ops.conv2d(ops.input("small", [1, 4, 4, 3], "int8"), ops.input("smallKernel", [2, 2, 3, 1], "int8")).dtype, "int8");
    assert.equal(ops.conv2d(ops.input("flags", [1, 4, 4, 3], "bool"), ops.input("flagKernel", [2, 2, 3, 1], "bool")).dtype, "int32");
});

test("convolution shape rules reject what cannot work", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 5, 5, 2]);
    const kernel = ops.input("kernel", [3, 3, 2, 4]);
    assert.throws(() => ops.conv2d(x, ops.input("wrong", [3, 3, 3, 4])), /takes 3 channels, but the image .* has 2/);
    assert.throws(() => ops.conv2d(ops.input("flat", [BATCH, 25]), kernel), /needs an image of shape \[batch, height, width, channels\]/);
    assert.throws(() => ops.conv2d(ops.input("batchInside", [2, BATCH, 5, 2]), kernel), /needs an image of shape/);
    assert.throws(() => ops.conv2d(x, ops.input("large", [7, 7, 2, 1])), /a 7 x 7 kernel does not fit a 5 x 5 image without padding/);
    assert.throws(() => ops.conv2d(x, kernel, [0, 1]), /two strides of at least 1/);
    assert.throws(() => ops.conv2d(x, kernel, [1, 1], "full"), /"valid" or "same", not "full"/);
    assert.throws(() => ops.conv2dTranspose(ops.conv2d(x, kernel), kernel, [6, 6]), /gives \[batch, 4, 4, 4\], not the input's/);
    assert.throws(() => ops.conv2dKernelGradient(x, ops.input("gradient", [BATCH, 2, 2, 4]), [3, 3]), /not the gradient's/);
    // Dilations, groups and pads.
    assert.throws(() => ops.conv2d(x, kernel, [1, 1], "valid", [3, 1]), /a 3 x 3 kernel \(spanning 7 x 3 with its dilations\) does not fit a 5 x 5 image without padding/);
    assert.throws(() => ops.conv2d(x, kernel, [1, 1], "valid", [0, 1]), /two dilations of at least 1/);
    assert.throws(() => ops.conv2d(x, kernel, [1, 1], "valid", [1, 1], 0), /at least 1 group/);
    assert.throws(() => ops.conv2d(x, kernel, [1, 1], "valid", [1, 1], 2), /in 2 group\(s\) takes 4 channels, but the image .* has 2/);
    assert.throws(() => ops.conv2d(x, ops.input("odd", [3, 3, 1, 3]), [1, 1], "valid", [1, 1], 2), /the kernel's 3 channels do not split into 2 groups/);
    assert.throws(() => ops.conv2d(x, kernel, [1, 1], "valid", [1, 1], 1, [1, 1, 1]), /pads of at least 0, \[top, bottom, left, right\]/);
    assert.throws(() => ops.conv2d(x, kernel, [1, 1], "valid", [1, 1], 1, [1, -1, 0, 0]), /pads of at least 0/);
    assert.throws(() => ops.conv2dKernelGradient(ops.input("three", [BATCH, 5, 5, 3]), ops.input("g", [BATCH, 3, 3, 4]), [3, 3], [1, 1], "valid", [1, 1], 2), /the image's 3 channels do not split into 2 groups/);
});

test("convolution shapes with dilations, groups and pads", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 9, 8, 6]);
    // A 3 x 3 kernel 2 rows and 3 columns apart spans 5 x 7.
    assert.deepEqual(ops.conv2d(x, ops.input("k", [3, 3, 6, 4]), [1, 1], "valid", [2, 3]).shape, [BATCH, 5, 2, 4]);
    assert.deepEqual(ops.conv2d(x, ops.input("k2", [3, 3, 6, 4]), [1, 1], "same", [2, 3]).shape, [BATCH, 9, 8, 4]);
    // Strides and dilations together, as PyTorch allows.
    assert.deepEqual(ops.conv2d(x, ops.input("k3", [3, 3, 6, 4]), [2, 2], "same", [2, 2]).shape, [BATCH, 5, 4, 4]);
    // Three groups of 2 channels, each giving 2 of the 6 results; a depthwise kernel.
    assert.deepEqual(ops.conv2d(x, ops.input("grouped", [3, 3, 2, 6]), [1, 1], "valid", [1, 1], 3).shape, [BATCH, 7, 6, 6]);
    assert.deepEqual(ops.conv2d(x, ops.input("depthwise", [3, 3, 1, 12]), [1, 1], "same", [1, 1], 6).shape, [BATCH, 9, 8, 12]);
    // pads [top, bottom, left, right] in place of the padding: causal along the width.
    assert.deepEqual(ops.conv2d(x, ops.input("row", [1, 3, 6, 4]), [1, 1], "valid", [1, 2], 1, [0, 0, 4, 0]).shape, [BATCH, 9, 8, 4]);
    assert.deepEqual(ops.conv2d(x, ops.input("k4", [3, 3, 6, 4]), [2, 1], "same", [1, 1], 1, [1, 0, 0, 2]).shape, [BATCH, 4, 8, 4]);
    // The transpose and the kernel gradient give back the shapes of the image and the kernel.
    const kernel = ops.input("kernel", [3, 2, 3, 4]);
    const y = ops.conv2d(x, kernel, [2, 1], "valid", [1, 2], 2, [1, 2, 0, 1]);
    assert.deepEqual(y.shape, [BATCH, 5, 7, 4]);
    assert.deepEqual(ops.conv2dTranspose(y, kernel, [9, 8], [2, 1], "valid", [1, 2], 2, [1, 2, 0, 1]).shape, [BATCH, 9, 8, 6]);
    assert.deepEqual(ops.conv2dKernelGradient(x, y, [3, 2], [2, 1], "valid", [1, 2], 2, [1, 2, 0, 1]).shape, [3, 2, 3, 4]);
});

test("convolutions of volumes: shapes along three axes, dtypes and what they reject", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 6, 7, 9, 4]);
    const kernel = ops.input("kernel", [3, 3, 2, 4, 6]);
    assert.deepEqual(ops.conv3d(x, kernel).shape, [BATCH, 4, 5, 8, 6]);
    assert.deepEqual(ops.conv3d(x, kernel, [2, 2, 3], "same").shape, [BATCH, 3, 4, 3, 6]);
    // Two taps 2 depths apart span 5 rows; groups of 2 channels; pads [front, back, ...].
    const grouped = ops.input("grouped", [2, 1, 1, 2, 6]);
    assert.deepEqual(ops.conv3d(x, grouped, [1, 1, 1], "valid", [2, 1, 1], 2, [1, 0, 0, 0, 2, 2]).shape, [BATCH, 5, 7, 13, 6]);
    const y = ops.conv3d(x, kernel, [2, 2, 2], "same", [1, 2, 1]);
    assert.deepEqual(y.shape, [BATCH, 3, 4, 5, 6]);
    assert.deepEqual(ops.conv3dTranspose(y, kernel, [6, 7, 9], [2, 2, 2], "same", [1, 2, 1]).shape, [BATCH, 6, 7, 9, 4]);
    assert.deepEqual(ops.conv3dKernelGradient(x, y, [3, 3, 2], [2, 2, 2], "same", [1, 2, 1]).shape, [3, 3, 2, 4, 6]);
    assert.equal(ops.conv3d(ops.input("bytes", [1, 3, 3, 3, 4], "int8"), ops.input("byteKernel", [2, 2, 2, 4, 1], "int8")).dtype, "int8");
    assert.equal(ops.conv3d(x, ops.input("double", [1, 1, 1, 4, 1], "float64")).dtype, "float64");

    assert.throws(() => ops.conv3d(ops.input("image", [BATCH, 7, 9, 4]), kernel), /needs a volume of shape \[batch, depth, height, width, channels\]/);
    assert.throws(() => ops.conv3d(x, ops.input("flat", [3, 3, 4, 6])), /a kernel of shape \[depth, height, width, input channels \/ groups, output channels\]/);
    assert.throws(() => ops.conv3d(x, ops.input("deep", [7, 1, 1, 4, 2])), /a 7 x 1 x 1 kernel does not fit a 6 x 7 x 9 volume without padding/);
    assert.throws(() => ops.conv3d(x, kernel, [1, 1]), /three strides of at least 1, \[depth, down, across\]/);
    assert.throws(() => ops.conv3d(x, kernel, [1, 1, 1], "valid", [1, 0, 1]), /three dilations of at least 1/);
    assert.throws(() => ops.conv3d(x, kernel, [1, 1, 1], "valid", [1, 1, 1], 1, [1, 1, 1, 1]), /pads of at least 0, \[front, back, top, bottom, left, right\]/);
    assert.throws(() => ops.conv3d(x, kernel, [1, 1, 1], "valid", [1, 1, 1], 2), /in 2 group\(s\) takes 8 channels, but the volume .* has 4/);
    assert.throws(() => ops.conv3dTranspose(y, kernel, [6, 7, 8], [2, 2, 2], "same", [1, 2, 1]), /gives \[batch, 3, 4, 4, 6\], not the input's/);
    assert.throws(() => ops.conv3dTranspose(y, kernel, [6, 7], [2, 2, 2], "same"), /the size of its result, \[depth, height, width\]/);
    assert.throws(() => ops.conv3dKernelGradient(x, ops.input("gradient", [BATCH, 2, 2, 2, 6]), [3, 3, 2]), /not the gradient's/);
});

test("pooling: shapes in one to three dimensions, strides that default to the window, dtypes and what it rejects", () => {
    const { ops } = newGraph();
    const sequence = ops.input("sequence", [BATCH, 9, 3]);
    const image = ops.input("image", [BATCH, 7, 8, 3]);
    const volume = ops.input("volume", [BATCH, 4, 5, 6, 2]);
    assert.deepEqual(ops.maxPool(sequence, [2]).shape, [BATCH, 4, 3]);
    assert.deepEqual(ops.maxPool(sequence, [3], [2]).shape, [BATCH, 4, 3]);
    assert.deepEqual(ops.avgPool(sequence, [3], [2], "same").shape, [BATCH, 5, 3]);
    assert.deepEqual(ops.avgPool(image, [2, 3]).shape, [BATCH, 3, 2, 3]);
    assert.deepEqual(ops.maxPool(image, [3, 3], [1, 2], "same").shape, [BATCH, 7, 4, 3]);
    assert.deepEqual(ops.maxPool(volume, [2, 2, 2]).shape, [BATCH, 2, 2, 3, 2]);
    assert.deepEqual(ops.avgPool(volume, [3, 1, 2], [2, 2, 4], "same").shape, [BATCH, 2, 3, 2, 2]);
    // A window larger than the input fits it only with padding.
    assert.deepEqual(ops.maxPool(sequence, [12], [1], "same").shape, [BATCH, 9, 3]);
    assert.equal(ops.maxPool(ops.input("ints", [1, 4, 2], "int32"), [2]).dtype, "int32");
    assert.equal(ops.maxPool(ops.input("bools", [1, 4, 2], "bool"), [2]).dtype, "bool");
    assert.equal(ops.avgPool(ops.input("bytes", [1, 4, 2], "uint8"), [2]).dtype, "float32");
    assert.equal(ops.avgPool(ops.input("halves", [1, 4, 2], "float16"), [2], [1], "same").dtype, "float16");

    assert.throws(() => ops.maxPool(image, [2]), /with a window along one axis needs \[batch, steps, channels\], but got \[batch, 7, 8, 3\]/);
    assert.throws(() => ops.avgPool(sequence, [2, 2, 2, 2]), /a window of one to three sizes of at least 1/);
    assert.throws(() => ops.maxPool(image, [2, 0]), /a window of one to three sizes of at least 1, one for each spatial axis, but got \[2, 0\]/);
    assert.throws(() => ops.maxPool(image, [2, 2], [1]), /needs a stride of at least 1 for each axis of its window \[2, 2\], but got \[1\]/);
    assert.throws(() => ops.maxPool(image, [2, 2], [2, 2], "causal"), /takes the padding "valid" or "same", not "causal"/);
    assert.throws(() => ops.avgPool(sequence, [10]), /"avgPool": a 10 window does not fit \[batch, 9, 3\] without padding/);
    assert.throws(() => ops.avgPool(ops.input("loose", [2, BATCH, 3]), [2]), /needs \[batch, steps, channels\]/);
});

test("pooling with PyTorch's padding: pads in place of the padding, ceilMode's last window, and what they reject", () => {
    const { ops } = newGraph();
    const sequence = ops.input("sequence", [BATCH, 9, 3]);
    const image = ops.input("image", [BATCH, 7, 8, 3]);
    const volume = ops.input("volume", [BATCH, 4, 5, 6, 2]);
    // floor((9 + 2 - 3) / 2) + 1 windows; the pads decide, whatever the padding says.
    assert.deepEqual(ops.maxPool(sequence, [3], [2], "valid", [1, 1]).shape, [BATCH, 5, 3]);
    assert.deepEqual(ops.maxPool(sequence, [3], [2], "same", [1, 1]).shape, [BATCH, 5, 3]);
    assert.deepEqual(ops.maxPool(volume, [2, 2, 2], null, "valid", [0, 1, 1, 0, 0, 0]).shape, [BATCH, 2, 3, 3, 2]);
    // ceilMode keeps a last window that only partly fits: 5 windows of 2 over 9 positions, not 4.
    assert.deepEqual(ops.maxPool(sequence, [2], [2], "valid", null, true).shape, [BATCH, 5, 3]);
    // Along the width, ceil((8 + 2 - 3) / 2) + 1 = 5; along the height both ways give 4.
    assert.deepEqual(ops.avgPool(image, [3, 3], [2, 2], "valid", [1, 1, 1, 1], true, true).shape, [BATCH, 4, 5, 3]);
    // But not one that would start in the padding after: of 5 positions padded by 1, 3 windows
    // of 2, as without ceilMode.
    assert.deepEqual(ops.maxPool(ops.input("five", [BATCH, 5, 1]), [2], [2], "valid", [1, 1], true).shape, [BATCH, 3, 1]);
    assert.deepEqual(ops.maxPoolGrad(sequence, ops.maxPool(sequence, [2], [2], "valid", [1, 0], true), ops.input("g", [BATCH, 5, 3]), [2], [2], "valid", [1, 0], true).shape, [BATCH, 9, 3]);

    assert.throws(() => ops.maxPool(image, [2, 2], null, "valid", [1, 1]), /"maxPool" with a window along two axes takes pads of at least 0, \[top, bottom, left, right\], but got \[1, 1\]/);
    assert.throws(() => ops.avgPool(sequence, [2], null, "valid", [-1, 0]), /takes pads of at least 0, \[before, after\], but got \[-1, 0\]/);
    assert.throws(() => ops.maxPool(sequence, [2], [2], "valid", [2, 0]), /"maxPool": with the pads \[2, 0\], a window along axis 1 of \[batch, 9, 3\] holds no position of it; each side's padding must be smaller than the window/);
    assert.throws(() => ops.avgPool(sequence, [2], [1], "valid", [0, 2]), /holds no position of it/);
    assert.throws(() => ops.maxPool(ops.input("short", [BATCH, 2, 1]), [5], [1], "valid", [1, 1]), /"maxPool": a 5 window does not fit \[batch, 2, 1\] with the pads \[1, 1\]/);
    assert.throws(() => ops.maxPool(sequence, [2], null, "valid", null, 1), /attribute "ceilMode" must be of type bool/);
    // countPadding is the average's alone.
    assert.throws(() => ops.maxPool(sequence, [2], null, "valid", null, false, true), /Op "maxPool" takes at most 6 argument\(s\), but got 7/);
});

test("resample, resize, spaceToDepth and depthToSpace: shapes, dtypes, defaults, and what they refuse", () => {
    const { ops } = newGraph();
    const image = ops.input("image", [BATCH, 6, 8, 3]);
    assert.deepEqual(ops.resample(image, 1, 13).shape, [BATCH, 13, 8, 3]);
    assert.deepEqual(ops.resample(image, -2, 2, "area").shape, [BATCH, 6, 2, 3]);
    assert.deepEqual(ops.resample(image, 2, 3).node.attrs, { "axis": 2, "size": 3, "method": "linear", "antialias": true, "transposed": false });
    const bytes = ops.input("bytes", [4, 2], "uint8");
    assert.equal(ops.resample(bytes, 0, 3, "cubic").dtype, "float32");
    assert.equal(ops.resample(ops.input("halves", [4, 2], "float16"), 0, 3, "bilinear").dtype, "float16");
    assert.equal(ops.resample(bytes, 0, 3, "nearest").dtype, "uint8");
    // Nearest's transpose adds: bools count as int32.
    assert.equal(ops.resample(ops.input("flags", [4, 2], "bool"), 0, 3, "nearest", true, true).dtype, "int32");
    assert.deepEqual(ops.resize(image, [3, 16]).shape, [BATCH, 3, 16, 3]);
    assert.deepEqual(ops.resize(ops.input("sequence", [BATCH, 9, 2]), [4], "lanczos5").shape, [BATCH, 4, 2]);
    assert.deepEqual(ops.resize(ops.input("volume", [2, 3, 4, 5, 1], "int8"), [6, 2, 5], "nearest").shape, [2, 6, 2, 5, 1]);
    assert.equal(ops.resize(ops.input("ints", [2, 3, 4, 1], "int32"), [3, 4]).dtype, "float32");
    assert.deepEqual(ops.spaceToDepth(image, 2).shape, [BATCH, 3, 4, 12]);
    assert.deepEqual(ops.depthToSpace(ops.input("deep", [BATCH, 2, 3, 8], "bool"), 2).shape, [BATCH, 4, 6, 2]);
    assert.equal(ops.depthToSpace(ops.input("deep4", [1, 2, 3, 8], "int4"), 2).dtype, "int4");

    assert.throws(() => ops.resample(image, 0, 4), /cannot scale the batch dimension/);
    assert.throws(() => ops.resample(image, 1, 0), /to at least one position, not 0/);
    assert.throws(() => ops.resample(ops.input("empty", [0, 2]), 0, 3), /needs at least one position to scale/);
    assert.throws(() => ops.resample(image, 1, 4, "bilinearly"), /resample's method is "nearest", "linear"/);
    assert.throws(() => ops.resample(image, 4, 4), /out of range/);
    assert.throws(() => ops.resize(image, [3]), /1 to 3 spatial axes of \[batch, ...axes, channels\]: 1 sizes for \[batch, 6, 8, 3\]/);
    assert.throws(() => ops.resize(image, [3, 0]), /at least one position along each axis, not 0/);
    assert.throws(() => ops.resize(ops.input("loose", [2, BATCH, 3]), [2]), /of a known size of at least 1/);
    assert.throws(() => ops.spaceToDepth(image, 4), /a height and width that blocks of 4 divide/);
    assert.throws(() => ops.depthToSpace(image, 2), /channels that blocks of 2 x 2 divide/);
    assert.throws(() => ops.spaceToDepth(ops.input("row", [BATCH, 4, 3]), 2), /needs images \[batch, height, width, channels\]/);
    assert.throws(() => ops.spaceToDepth(image, 0), /a block size of at least 1/);
});

test("gather and scatterAdd: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const table = ops.input("table", [10, 4, 2]);
    const indices = ops.input("indices", [BATCH, 3], "int32");
    const picked = ops.gather(table, indices);
    assert.deepEqual(picked.shape, [BATCH, 3, 4, 2]);
    assert.equal(picked.dtype, "float32");
    assert.equal(ops.gather(ops.input("bytes", [5], "uint8"), ops.input("small", [2], "uint4")).dtype, "uint8");
    assert.deepEqual(ops.scatterAdd(indices, picked, 10).shape, [10, 4, 2]);
    assert.equal(ops.scatterAdd(indices, ops.input("flags", [BATCH, 3], "bool"), 4).dtype, "int32");

    assert.throws(() => ops.gather(table, ops.input("floats", [3])), /gather needs integer indices, not float32/);
    assert.throws(() => ops.gather(table, ops.input("flagIndices", [3], "bool")), /integer indices, not bool/);
    assert.throws(() => ops.gather(ops.input("scalar", []), indices), /takes rows of a tensor, but got a scalar/);
    assert.throws(() => ops.gather(ops.input("batched", [BATCH, 4]), indices), /without the batch dimension, but got \[batch, 4\]/);
    assert.throws(() => ops.scatterAdd(indices, ops.input("short", [BATCH, 2, 4]), 10), /begins with the shape of the indices, \[batch, 3\]/);
    assert.throws(() => ops.scatterAdd(ops.input("rowIndices", [3], "int32"), ops.input("batchRows", [3, BATCH]), 10), /the rows of \[3, batch\] have the batch dimension/);
    assert.throws(() => ops.scatterAdd(indices, picked, -1), /at least 0 rows/);
});

test("indexSelect and indexAdd: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 5, 3]);
    const indices = ops.input("indices", [4], "int32");
    const picked = ops.indexSelect(x, indices, 1);
    assert.deepEqual(picked.shape, [BATCH, 4, 3]);
    assert.equal(picked.dtype, "float32");
    assert.deepEqual(ops.indexSelect(x, ops.input("small", [7], "uint4"), -1).shape, [BATCH, 5, 7]);
    assert.equal(ops.indexSelect(ops.input("bytes", [2, 6], "uint8"), indices, 1).dtype, "uint8");
    // In front of the batch dimension, and of a multiple of it.
    assert.deepEqual(ops.indexSelect(ops.input("front", [3, BATCH]), indices, 0).shape, [4, BATCH]);
    assert.deepEqual(ops.indexSelect(ops.reshape(x, [-1, 3]), indices, 1).shape, [batchTimes(5), 4]);
    assert.deepEqual(ops.indexAdd(picked, indices, 1, 5).shape, [BATCH, 5, 3]);
    assert.deepEqual(ops.indexAdd(picked, indices, -2, 0).shape, [BATCH, 0, 3]);
    assert.equal(ops.indexAdd(ops.input("flags", [BATCH, 4], "bool"), indices, 1, 2).dtype, "int32");

    assert.throws(() => ops.indexSelect(x, ops.input("floats", [4]), 1), /indexSelect needs integer indices, not float32/);
    assert.throws(() => ops.indexSelect(x, indices, 0), /indexSelect cannot pick along the batch dimension \(axis 0 of \[batch, 5, 3\]\)/);
    assert.throws(() => ops.indexSelect(ops.reshape(x, [-1, 3]), indices, 0), /cannot pick along the batch dimension \(axis 0 of \[batch\*5, 3\]\)/);
    assert.throws(() => ops.indexSelect(x, ops.input("table", [2, 2], "int32"), 1), /a 1-D list of indices of a known length, but got \[2, 2\]/);
    assert.throws(() => ops.indexSelect(x, ops.input("perSample", [BATCH], "int32"), 1), /of a known length, but got \[batch\]/);
    assert.throws(() => ops.indexSelect(x, indices, 3), /Axis 3 is out of range/);
    assert.throws(() => ops.indexAdd(x, indices, 1, 5), /a slice of values per index: 4 along axis 1, but \[batch, 5, 3\] has 5/);
    assert.throws(() => ops.indexAdd(picked, indices, 1, -1), /a size of at least 0, not -1/);
    assert.throws(() => ops.indexAdd(picked, ops.input("bools", [4], "bool"), 1, 5), /indexAdd needs integer indices, not bool/);
    assert.throws(() => ops.indexAdd(ops.input("batchFirst", [4, BATCH]), indices, 1, 5), /indexAdd cannot pick along the batch dimension/);
});

test("indexMax and indexMaxGrad: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const values = ops.input("values", [BATCH, 4, 3]);
    const indices = ops.input("indices", [4], "int32");
    const largest = ops.indexMax(values, indices, 1, 5);
    assert.deepEqual(largest.shape, [BATCH, 5, 3]);
    assert.equal(largest.dtype, "float32");
    assert.deepEqual(ops.indexMax(values, indices, -2, 0).shape, [BATCH, 0, 3]);
    // The values' dtype, bools and packed ones too: no sum widens them.
    for (const dtype of ["bool", "uint8", "int4", "bfloat16", "fp8_e4m3"]) {
        assert.equal(ops.indexMax(ops.input(`of ${dtype}`, [BATCH, 4], dtype), indices, 1, 2).dtype, dtype);
    }
    assert.deepEqual(ops.indexMax(ops.input("front", [4, BATCH]), ops.input("short", [4], "uint8"), 0, 2).shape, [2, BATCH]);
    assert.throws(() => ops.indexMax(largest, indices, 1, 5), /indexMax needs a slice of values per index: 4 along axis 1, but \[batch, 5, 3\] has 5/);
    assert.throws(() => ops.indexMax(values, indices, 1, -1), /indexMax needs a size of at least 0, not -1/);
    assert.throws(() => ops.indexMax(values, ops.input("floats", [4]), 1, 5), /indexMax needs integer indices, not float32/);
    assert.throws(() => ops.indexMax(values, ops.input("table", [2, 2], "int32"), 1, 5), /indexMax needs a 1-D list of indices of a known length, but got \[2, 2\]/);
    assert.throws(() => ops.indexMax(ops.input("batchFirst", [4, BATCH]), indices, 1, 5), /indexMax cannot pick along the batch dimension/);

    const shares = ops.indexMaxGrad(values, indices, largest, largest, 1);
    assert.deepEqual(shares.shape, [BATCH, 4, 3]);
    assert.equal(shares.dtype, "float32");
    assert.equal(ops.indexMaxGrad(values, indices, largest, ops.cast(largest, "float64"), 1).dtype, "float64");
    assert.equal(ops.indexMaxGrad(values, indices, largest, ops.cast(largest, "int32"), 1).dtype, "float32");
    assert.equal(ops.indexMaxGrad(values, indices, largest, ops.cast(largest, "bfloat16"), 1).dtype, "bfloat16");
    assert.throws(() => ops.indexMaxGrad(values, ops.input("more", [5], "int32"), largest, largest, 1), /indexMaxGrad needs an index per slice of values along axis 1: \[batch, 4, 3\] has 4, the indices are \[5\]/);
    assert.throws(() => ops.indexMaxGrad(values, indices, ops.input("wide", [BATCH, 5, 2]), largest, 1), /y must have the shape of values but along axis 1/);
    assert.throws(() => ops.indexMaxGrad(values, indices, largest, ops.input("fewer", [BATCH, 2, 3]), 1), /y and g must have one shape, but have \[batch, 5, 3\] and \[batch, 2, 3\]/);
    assert.throws(() => ops.indexMaxGrad(values, ops.input("bools", [4], "bool"), largest, largest, 1), /indexMaxGrad needs integer indices, not bool/);
});

test("takeAlong and addAlong: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 5, 3]);
    const indices = ops.input("indices", [BATCH, 4, 3], "int32");
    const picked = ops.takeAlong(x, indices, 1);
    assert.deepEqual(picked.shape, [BATCH, 4, 3]);
    assert.equal(picked.dtype, "float32");
    assert.deepEqual(ops.takeAlong(x, ops.input("last", [BATCH, 5, 7], "uint4"), -1).shape, [BATCH, 5, 7]);
    assert.equal(ops.takeAlong(ops.input("bytes", [2, 6], "uint8"), ops.input("pairs", [2, 2], "int8"), 1).dtype, "uint8");
    // In front of the batch dimension.
    assert.deepEqual(ops.takeAlong(ops.input("front", [3, BATCH]), ops.input("frontIndices", [4, BATCH], "int32"), 0).shape, [4, BATCH]);
    assert.deepEqual(ops.addAlong(picked, indices, 1, 5).shape, [BATCH, 5, 3]);
    assert.deepEqual(ops.addAlong(picked, indices, -2, 0).shape, [BATCH, 0, 3]);
    assert.equal(ops.addAlong(ops.input("flags", [BATCH, 4, 3], "bool"), indices, 1, 2).dtype, "int32");

    assert.throws(() => ops.takeAlong(x, ops.input("floats", [BATCH, 4, 3]), 1), /takeAlong needs integer indices, not float32/);
    assert.throws(() => ops.takeAlong(x, indices, 0), /takeAlong cannot pick along the batch dimension \(axis 0 of \[batch, 5, 3\]\)/);
    assert.throws(() => ops.takeAlong(x, ops.input("narrower", [BATCH, 4, 2], "int32"), 1), /takeAlong needs indices of the shape of x, \[batch, 5, 3\], but along axis 1, not \[batch, 4, 2\]/);
    assert.throws(() => ops.takeAlong(x, ops.input("flat", [4], "int32"), 1), /indices of the shape of x/);
    assert.throws(() => ops.takeAlong(ops.input("table", [5, 3]), ops.input("perSample", [BATCH, 3], "int32"), 0), /takeAlong cannot pick along the batch dimension \(axis 0 of \[batch, 3\]\)/);
    assert.throws(() => ops.takeAlong(x, indices, 3), /Axis 3 is out of range/);
    assert.throws(() => ops.addAlong(picked, ops.input("other", [BATCH, 4, 2], "int32"), 1, 5), /addAlong needs indices of the shape of the values, \[batch, 4, 3\], not \[batch, 4, 2\]/);
    assert.throws(() => ops.addAlong(picked, indices, 1, -1), /a size of at least 0, not -1/);
    assert.throws(() => ops.addAlong(picked, ops.input("bools", [BATCH, 4, 3], "bool"), 1, 5), /addAlong needs integer indices, not bool/);
    assert.throws(() => ops.addAlong(picked, indices, 0, 5), /addAlong cannot add along the batch dimension/);
});

test("argSort, sort, argTopK and topK: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 5, 3], "float16");
    const order = ops.argSort(x, 1, true);
    assert.deepEqual(order.shape, [BATCH, 5, 3]);
    assert.equal(order.dtype, "int32");
    assert.equal(ops.argSort(ops.input("flags", [4], "bool")).dtype, "int32");
    assert.deepEqual(ops.sort(x).shape, [BATCH, 5, 3]);
    assert.equal(ops.sort(x, -2).dtype, "float16");
    assert.deepEqual(ops.argTopK(x, 2, 1).shape, [BATCH, 2, 3]);
    assert.equal(ops.argTopK(x, 2, 1).dtype, "int32");
    assert.deepEqual(ops.topK(x, 3).shape, [BATCH, 5, 3]);
    assert.deepEqual(ops.topK(x, 0, -1, false).shape, [BATCH, 5, 0]);
    assert.equal(ops.topK(ops.input("bytes", [2, 6], "uint8"), 4).dtype, "uint8");
    // The defaults: the last axis, from the smallest; the k largest.
    assert.deepEqual(order.node.attrs, { "axis": 1, "descending": true });
    assert.deepEqual(ops.argSort(x).node.attrs, { "axis": -1, "descending": false });
    assert.deepEqual(ops.argTopK(x, 2).node.attrs, { "k": 2, "axis": -1, "largest": true });

    assert.throws(() => ops.argSort(x, 0), /argSort cannot sort along the batch dimension \(axis 0 of \[batch, 5, 3\]\)/);
    assert.throws(() => ops.sort(x, 0), /sort cannot sort along the batch dimension/);
    assert.throws(() => ops.argSort(x, 3), /Axis 3 is out of range/);
    assert.throws(() => ops.topK(x, 4), /topK needs a k from 0 to 3, the size of axis -1 of \[batch, 5, 3\], not 4/);
    assert.throws(() => ops.argTopK(x, -1, 1), /argTopK needs a k from 0 to 5, the size of axis 1 of \[batch, 5, 3\], not -1/);
    assert.throws(() => ops.argTopK(x, 1.5), /attribute "k" must be of type int/);
    assert.throws(() => ops.topK(x, 1, 0), /topK cannot pick the best along the batch dimension/);
});

test("einsum: shapes, dtypes, the batch dimension, and what it refuses", () => {
    const { ops } = newGraph();
    const q = ops.input("q", [BATCH, 3, 4, 5], "float32");
    const k = ops.input("k", [BATCH, 3, 6, 5], "float16");
    const scores = ops.einsum("bhqd,bhkd->bhqk", q, k);
    assert.deepEqual([scores.shape, scores.dtype], [[BATCH, 3, 4, 6], "float32"]);
    assert.deepEqual([scores.node.inputs.length, scores.node.attrs], [2, { "equation": "bhqd,bhkd->bhqk" }]);
    assert.deepEqual(ops.einsum("...qd,...kd->...qk", q, k).shape, [BATCH, 3, 4, 6]);
    assert.deepEqual(ops.einsum("bhqd, bhkd -> bkhq", q, k).shape, [BATCH, 6, 3, 4]);
    assert.deepEqual(ops.einsum("bhqd,bhkd->hbqk", q, k).shape, [3, BATCH, 4, 6]);
    // One operand: its letters missing from the result summed, "..." too.
    assert.deepEqual(ops.einsum("bhqd->bq", q).shape, [BATCH, 4]);
    assert.deepEqual(ops.einsum("b...d->db", q).shape, [5, BATCH]);
    assert.deepEqual(ops.einsum("...d->d", q).shape, [5]);
    assert.deepEqual(ops.einsum("bhqd->", q).shape, []);
    // Without "->": "..." and then the letters named once, in alphabetical order, capitals first.
    const m = ops.input("m", [2, 3], "int8");
    const n = ops.input("n", [3, 7], "int8");
    assert.deepEqual([ops.einsum("ij,jk", m, n).shape, ops.einsum("ij,jk", m, n).dtype], [[2, 7], "int8"]);
    assert.deepEqual(ops.einsum("aj,jB", m, n).shape, [7, 2]);
    assert.deepEqual(ops.einsum("bA,Ab", m, ops.input("t", [3, 2], "int8")).shape, []);
    assert.deepEqual(ops.einsum("ba", m).shape, [3, 2]);
    assert.deepEqual(ops.einsum("...ij,...jk", q, ops.input("w", [BATCH, 3, 5, 2])).shape, [BATCH, 3, 4, 2]);
    // "..." aligned from the last: the second operand's covers the last of the first's.
    assert.deepEqual(ops.einsum("...ij,...jk->...ik", q, ops.input("v", [3, 5, 2])).shape, [BATCH, 3, 4, 2]);
    // The batch dimension as columns (the operands swap places), summed, or in the rows.
    const x = ops.input("x", [BATCH, 3], "float32");
    assert.deepEqual(ops.einsum("ij,bj->ib", ops.input("weights", [4, 3]), x).shape, [4, BATCH]);
    assert.deepEqual(ops.einsum("bi,bj->ij", x, x).shape, [3, 3]);
    // dtypes: matmul's of two operands, reduceSum's of one; bools count in int32.
    const flags = ops.input("flags", [2, 3], "bool");
    assert.equal(ops.einsum("ij,ij->i", flags, flags).dtype, "int32");
    assert.equal(ops.einsum("ij->ji", flags).dtype, "int32");
    assert.equal(ops.einsum("ij->ji", ops.input("halves", [2, 2], "bfloat16")).dtype, "bfloat16");

    assert.throws(() => ops.einsum("i,i,i->i", x, x, x), /einsum multiplies one or two operands, not 3 \("i,i,i->i"\)/);
    assert.throws(() => ops.einsum("bii->b", ops.input("square", [BATCH, 3, 3])), /einsum takes a diagonal: a letter twice in one operand \("bii->b"\)/);
    assert.throws(() => ops.einsum("ij,jk->k", m, n), /einsum sums a letter of one operand alone \("ij,jk->k"\)/);
    assert.throws(() => ops.einsum("ij,jk->ik", m, m), /einsum has the letter "j" of size 3 and 2, which it does not broadcast \("ij,jk->ik"\)/);
    assert.throws(() => ops.einsum("...i,...i->...", q, ops.input("short", [6, 5])), /einsum has an axis of "\.\.\." of size 4 and 6/);
    assert.throws(() => ops.einsum("ijk,jk->i", m, n), /einsum names 3 axes of operand 1, which has 2 \(\[2, 3\]\)/);
    assert.throws(() => ops.einsum("ij,jk->ik", m), /einsum names 2 operand\(s\), but got 1/);
    assert.throws(() => ops.einsum("i1,j->ij", m, n), /einsum needs terms of letters and at most one "\.\.\." each/);
    assert.throws(() => ops.einsum("ij->ij->i", m), /einsum needs terms of letters/);
    assert.throws(() => ops.einsum("ij->iz", m), /einsum names a letter of the result twice, or one that no operand has \("ij->iz"\)/);
    assert.throws(() => ops.einsum("ij->ii", m), /einsum names a letter of the result twice/);
    assert.throws(() => ops.einsum("bi,ci->bc", x, x), /einsum would give a result with two batch dimensions, \[batch, batch\]/);
    assert.throws(() => ops.einsum("bz,k->bzk", ops.input("none", [BATCH, 0]), ops.input("few", [2])), /einsum cannot merge the batch dimension with an axis of size 0 \("bz,k->bzk"\)/);
    assert.throws(() => ops.einsum(3, m), /attribute "equation" must be of type string/);
});

test("flip, roll, pad, tile, repeat, stack, split, oneHot and classValue: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 2, 3], "int8");
    assert.deepEqual(ops.flip(x, [1, -1]).shape, [BATCH, 2, 3]);
    assert.equal(ops.flip(x, [2]).dtype, "int8");
    assert.deepEqual(ops.roll(x, -7, 2).shape, [BATCH, 2, 3]);
    assert.deepEqual(ops.pad(x, [0, 0, 1, 2, 3, 0]).shape, [BATCH, 5, 6]);
    assert.deepEqual(ops.pad(x, [0, 0, 0, 0, 7, 7], "reflect").shape, [BATCH, 2, 17]);
    assert.equal(ops.pad(x, [0, 0, 1, 1, 1, 1], "constant", 3).dtype, "int8");
    assert.deepEqual(ops.pad(ops.input("empty", [BATCH, 0]), [0, 0, 1, 1]).shape, [BATCH, 2]);
    assert.deepEqual(ops.tile(x, [1, 3, 2]).shape, [BATCH, 6, 6]);
    assert.deepEqual(ops.repeat(x, 4, -1).shape, [BATCH, 2, 12]);
    assert.deepEqual(ops.stack([x, x, x], 1).shape, [BATCH, 3, 2, 3]);
    assert.deepEqual(ops.stack([x, x], -1).shape, [BATCH, 2, 3, 2]);
    assert.deepEqual(ops.stack([x]).shape, [1, BATCH, 2, 3]);
    assert.equal(ops.stack([ops.input("e4m3", [2], "fp8_e4m3"), ops.input("e4m3nan", [2], "float8_e4m3_nan")]).dtype, "fp8_e4m3");
    assert.deepEqual(ops.split(x, [1, 0, 2], 2).map((part) => part.shape), [[BATCH, 2, 1], [BATCH, 2, 0], [BATCH, 2, 2]]);
    assert.deepEqual(ops.split(x, 3, -1).map((part) => part.shape), [[BATCH, 2, 1], [BATCH, 2, 1], [BATCH, 2, 1]]);
    assert.deepEqual(ops.split(x, 1, 1).map((part) => part.node.op), ["slice"]);
    const classes = ops.oneHot(ops.input("labels", [BATCH, 4], "uint8"), 10);
    assert.deepEqual(classes.shape, [BATCH, 4, 10]);
    assert.equal(classes.dtype, "float32");
    assert.equal(ops.oneHot(ops.input("label", [], "int32"), 3, "bool").dtype, "bool");
    assert.deepEqual(ops.oneHot(ops.input("scalarLabel", [], "int4"), 3, "int8").shape, [3]);
    const scores = ops.input("scores", [BATCH, 4, 10], "bfloat16");
    const picked = ops.classValue(scores, ops.input("targets", [BATCH, 4], "int32"));
    assert.deepEqual([picked.shape, picked.dtype], [[BATCH, 4], "bfloat16"]);
    assert.throws(() => ops.classValue(scores, ops.input("few", [BATCH, 3], "int32")), /classValue takes values \[\.\.\., classes\] and targets of their shape without the classes, not \[batch, 4, 10\] and \[batch, 3\]/);

    assert.throws(() => ops.flip(x, [0]), /flip cannot work along the batch dimension \(axis 0 of \[batch, 2, 3\]\)/);
    assert.throws(() => ops.flip(x, [1, -2]), /flip needs each axis once, but got \[1, -2\]/);
    assert.throws(() => ops.roll(x, 1, 0), /roll cannot work along the batch dimension/);
    assert.throws(() => ops.pad(x, [0, 0, 1, 1]), /a pair \[before, after\] for each of the 3 axes of \[batch, 2, 3\]: 6 numbers, not 4/);
    assert.throws(() => ops.pad(x, [1, 0, 0, 0, 0, 0]), /pad cannot pad the batch dimension/);
    assert.throws(() => ops.pad(x, [0, 0, -1, 0, 0, 0]), /no fewer than 0 elements, but got \[-1, 0\] for axis 1/);
    assert.throws(() => ops.pad(x, [0, 0, 1, 1, 0, 0], "edge"), /"constant", "reflect", "replicate" or "circular", not "edge"/);
    assert.throws(() => ops.pad(ops.input("nothing", [BATCH, 0]), [0, 0, 1, 1], "reflect"), /in mode "reflect" picks from the axis, but axis 1 of \[batch, 0\] is empty/);
    assert.throws(() => ops.pad(x, [0, 0, 1, 1, 0, 0], "constant", NaN), /attribute "value" must be of type number/);
    assert.throws(() => ops.tile(x, [1, 2]), /a number of copies for each of the 3 axes of \[batch, 2, 3\], but got \[1, 2\]/);
    assert.throws(() => ops.tile(x, [2, 1, 1]), /tile cannot copy along the batch dimension/);
    assert.throws(() => ops.tile(x, [1, 0, 1]), /tile needs whole numbers of copies of at least 1, not 0/);
    assert.throws(() => ops.repeat(x, 2, 0), /repeat cannot work along the batch dimension/);
    assert.throws(() => ops.repeat(x, 0, 1), /repeat needs whole numbers of copies of at least 1, not 0/);
    assert.throws(() => ops.stack([x, ops.input("other", [BATCH, 3, 2], "int8")]), /stack needs values of one shape, but got \[batch, 2, 3\], \[batch, 3, 2\]/);
    assert.throws(() => ops.stack([x, ops.cast(x, "int16")]), /stack needs values of one dtype, but got int8, int16/);
    assert.throws(() => ops.stack([x], 4), /Axis 4 is out of range/);
    assert.throws(() => ops.split(x, [1, 1], 2), /sizes that add up to 3, the size of axis 2 of \[batch, 2, 3\], but got \[1, 1\]/);
    assert.throws(() => ops.split(x, 2, 2), /cannot cut axis 2 of \[batch, 2, 3\], of 3, into 2 parts of one size/);
    assert.throws(() => ops.split(x, 2, 0), /split cannot cut the batch dimension/);
    assert.throws(() => ops.split([1, 2], 2), /split takes a value of the graph/);
    assert.throws(() => ops.oneHot(ops.input("floatLabels", [3]), 2), /oneHot needs integer indices, not float32/);
    assert.throws(() => ops.oneHot(ops.input("moreLabels", [3], "int32"), -1), /a depth of at least 0, not -1/);
});

test("argMax, cumulativeSum and the reductions made of reduceMax: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 2, 3], "int8");
    assert.deepEqual(ops.argMax(x).shape, [BATCH, 2]);
    assert.deepEqual(ops.argMax(x, 1, true).shape, [BATCH, 1, 3]);
    assert.deepEqual(ops.argMax(x, 0).shape, [2, 3]);
    assert.equal(ops.argMax(ops.input("flags", [4], "bool")).dtype, "int32");
    assert.deepEqual(ops.argMin(x, -2).shape, [BATCH, 3]);
    assert.equal(ops.argMin(x).dtype, "int32");
    assert.deepEqual(ops.argMax(ops.input("empty", [2, 0]), 1).shape, [2]);
    assert.deepEqual(ops.reduceMin(x, [1, 2]).shape, [BATCH]);
    assert.equal(ops.reduceMin(x).dtype, "int8");
    assert.equal(ops.reduceMin(ops.input("bools", [3], "bool")).dtype, "bool");
    assert.deepEqual(ops.logSumExp(x, [2], true).shape, [BATCH, 2, 1]);
    assert.equal(ops.logSumExp(x).dtype, "float32");
    assert.equal(ops.logSumExp(ops.input("half", [3], "float16")).dtype, "float16");
    assert.deepEqual(ops.reduceAny(x, [1]).shape, [BATCH, 3]);
    assert.equal(ops.reduceAny(x).dtype, "bool");
    assert.equal(ops.reduceAll(ops.input("floats", [3])).dtype, "bool");
    assert.deepEqual(ops.cumulativeSum(x, 2).shape, [BATCH, 2, 3]);
    assert.deepEqual(ops.cumulativeSum(x, 0).node.attrs, { "axis": 0, "exclusive": false, "reverse": false });
    assert.equal(ops.cumulativeSum(x, 1).dtype, "int8");
    assert.equal(ops.cumulativeSum(ops.input("marks", [5], "bool"), -1, true, true).dtype, "int32");

    assert.throws(() => ops.argMax(x, 3), /Axis 3 is out of range for a tensor with 3 dimensions/);
    assert.throws(() => ops.argMax(ops.input("scalar", [])), /Axis -1 is out of range for a tensor with 0 dimensions/);
    assert.throws(() => ops.argMin(x, 1.5), /attribute "axis" must be of type int/);
    assert.throws(() => ops.reduceMin(x, [3]), /out of range/);
    assert.throws(() => ops.cumulativeSum(x, -4), /Axis -4 is out of range/);
    assert.throws(() => ops.cumulativeSum(x), /attribute "axis"/);
});

test("concat and slice: shapes, dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const a = ops.input("a", [BATCH, 2, 3]);
    const b = ops.input("b", [BATCH, 2, 5]);
    assert.deepEqual(ops.concat([a, b], -1).shape, [BATCH, 2, 8]);
    assert.deepEqual(ops.concat([a, a, a], 1).shape, [BATCH, 6, 3]);
    assert.deepEqual(ops.concat([a], 2).shape, [BATCH, 2, 3]);
    assert.equal(ops.concat([ops.input("x8", [2], "fp8_e4m3"), ops.input("y8", [3], "float8_e4m3_nan")], 0).dtype, "fp8_e4m3");
    assert.deepEqual(ops.slice(b, -1, 1, 3).shape, [BATCH, 2, 3]);
    assert.deepEqual(ops.slice(b, 1, 0, 0).shape, [BATCH, 0, 5]);
    assert.equal(ops.slice(ops.input("ints", [4], "int16"), 0, 1, 2).dtype, "int16");

    assert.throws(() => ops.concat([a, b], 1), /agree except along axis 1, but got \[batch, 2, 3\], \[batch, 2, 5\]/);
    assert.throws(() => ops.concat([a, ops.input("flat", [BATCH, 6])], -1), /agree except along axis -1/);
    assert.throws(() => ops.concat([a, a], 0), /cannot join along the batch dimension/);
    assert.throws(() => ops.concat([a, ops.cast(a, "float16")], -1), /one dtype, but got float32, float16\. Cast them to one first/);
    assert.throws(() => ops.concat([ops.input("scalar", [])], 0), /out of range for a tensor with 0 dimensions/);
    assert.throws(() => ops.concat([], 0), /takes one or more inputs, but got 0/);
    assert.throws(() => ops.concat(a, b, 0), /takes its inputs as an array: ops\.concat\(\[a, b, \.\.\.\], \.\.\.\)/);
    assert.throws(() => ops.slice(b, 0, 0, 1), /cannot cut the batch dimension/);
    assert.throws(() => ops.slice(b, 2, 3, 3), /3 element\(s\) from 3 do not fit in axis 2 of \[batch, 2, 5\], which has 5/);
    assert.throws(() => ops.slice(b, 2, -1, 1), /from -1 do not fit/);
});

test("randomUniform: the shape it is given, float32, and a uint32 scalar step", () => {
    const { ops } = newGraph();
    const step = ops.input("step", [], "uint32");
    const draws = ops.randomUniform(step, [BATCH, 3], 7, "stream");
    assert.deepEqual(draws.shape, [BATCH, 3]);
    assert.equal(draws.dtype, "float32");
    assert.deepEqual(draws.node.attrs, { "shape": [BATCH, 3], "seed": 7, "stream": "stream" });
    assert.deepEqual(ops.randomUniform(step, [2]).node.attrs, { "shape": [2], "seed": 0, "stream": "" });

    assert.throws(() => ops.randomUniform(ops.input("wide", [2], "uint32"), [2]), /takes the step as a scalar, but got shape \[2\]/);
    assert.throws(() => ops.randomUniform(ops.input("signed", [], "int32"), [2]), /takes the step as uint32, not int32/);
    assert.throws(() => ops.randomUniform(step, [2], 2 ** 32), /seed of randomUniform must be an integer from 0 to 4294967295/);
    assert.throws(() => ops.randomUniform(step, [BATCH, BATCH]), /more than one batch dimension/);

    // randomNormal: the same rules, and two draws of randomUniform from streams of their own.
    const normal = ops.randomNormal(step, [BATCH, 3], 7, "noise");
    assert.deepEqual(normal.shape, [BATCH, 3]);
    assert.equal(normal.dtype, "float32");
    assert.deepEqual(ops.randomNormal(step, [2]).node.attrs, { "shape": [2], "seed": 0, "stream": "" });
    assert.throws(() => ops.randomNormal(ops.input("signedStep", [], "int32"), [2]), /randomNormal takes the step as uint32, not int32/);
    assert.throws(() => ops.randomNormal(step, [2], -1), /seed of randomNormal must be an integer/);
    assert.throws(() => ops.randomNormal(step, [BATCH, BATCH]), /randomNormal: shape \[batch, batch\] has more than one batch dimension/);
});

test("composite ops: their shapes and dtypes are those of their decompositions", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 3]);
    assert.deepEqual(ops.softmax(x).shape, [BATCH, 4, 3]);
    assert.equal(ops.logSoftmax(ops.input("ints", [2, 3], "int8"), 0).dtype, "float32");
    assert.equal(ops.sigmoid(ops.input("half", [3], "float16")).dtype, "float16");
    assert.deepEqual(ops.variance(x, [0, 1]).shape, [3]);
    assert.deepEqual(ops.variance(x, [0, 1], true).shape, [1, 1, 3]);
    assert.equal(ops.variance(ops.input("bytes", [5], "uint8")).dtype, "float32");
    const scale = ops.input("scale", [3]);
    const normalized = ops.normalize(x, scale, scale, [0, 1]);
    assert.deepEqual(normalized.shape, [BATCH, 4, 3]);
    assert.deepEqual(normalized.node.attrs, { "axes": [0, 1], "epsilon": 1e-3 });
    assert.equal(ops.normalize(x, scale, scale, [-1], 0).node.attrs.epsilon, 0);
    const statistics = ops.input("statistics", [1, 1, 3]);
    assert.deepEqual(ops.normalizeGrad(x, scale, x, statistics, statistics, [0, 1], 1e-5).shape, [BATCH, 4, 3]);
    const given = ops.normalizeWith(x, scale, scale, ops.input("mean", [3]), statistics, [0, 1]);
    assert.deepEqual([given.shape, given.dtype, given.node.attrs], [[BATCH, 4, 3], "float32", { "axes": [0, 1] }]);
    assert.equal(getOp("normalizeWith").elementwise, true);
    // The decompositions are what these ops compute.
    for (const name of ["softmax", "logSoftmax", "sigmoid", "variance", "normalize", "normalizeWith", "normalizeGrad"]) {
        assert.equal(typeof getOp(name).decompose, "function", name);
        assert.equal(hasReferenceKernel(name), false, name);
    }
    assert.equal(getOp("sigmoid").elementwise, true);
});

test("normalize and normalizeGrad refuse what they cannot use", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 3]);
    const scale = ops.input("scale", [3]);
    assert.throws(() => ops.normalize(ops.input("ints", [2, 3], "int32"), ops.input("intScale", [3], "int32"), ops.input("intOffset", [3], "int32"), [0]), /takes float16, float32 or float64, not int32\. Cast to float32 first/);
    assert.throws(() => ops.normalize(ops.cast(x, "fp8_e4m3"), ops.input("narrowScale", [3], "fp8_e4m3"), ops.input("narrowOffset", [3], "fp8_e4m3"), [0]), /not fp8_e4m3/);
    assert.throws(() => ops.normalize(x, ops.cast(scale, "float16"), scale, [0]), /one dtype, but got float32, float16, float32/);
    assert.throws(() => ops.normalize(x, ops.input("wide", [4]), scale, [0]), /the scale, \[4\], does not broadcast to the shape of x, \[batch, 4, 3\]/);
    assert.throws(() => ops.normalize(x, scale, ops.input("tall", [2, 4, 3]), [0]), /the offset, \[2, 4, 3\], does not broadcast/);
    assert.throws(() => ops.normalize(x, scale, scale, [0], -1), /epsilon must be at least 0, not -1/);
    assert.throws(() => ops.normalize(x, scale, scale, [3]), /out of range/);
    assert.throws(() => ops.normalize(x, scale, scale, [0], NaN), /attribute "epsilon" must be of type number/);
    assert.throws(() => ops.normalizeGrad(x, scale, ops.input("short", [BATCH, 4, 2]), scale, scale, [0]), /the gradient, \[batch, 4, 2\], must have the shape of x/);
    assert.throws(() => ops.normalizeWith(x, scale, scale, ops.input("wideMean", [4]), scale, [0, 1]), /normalizeWith: the mean, \[4\], does not broadcast to the shape of x/);
    assert.throws(() => ops.normalizeWith(x, scale, scale, scale, ops.cast(scale, "float64"), [0, 1]), /one dtype, but got float32, float32, float32, float32, float64/);
    assert.throws(() => ops.normalizeWith(x, scale, scale, scale, scale, [3]), /out of range/);
});

test("attention and its gradient: their shapes and dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const q = ops.input("q", [BATCH, 4, 2, 3]);
    const k = ops.input("k", [BATCH, 5, 2, 3]);
    const v = ops.input("v", [BATCH, 5, 2, 6]);
    const mask = ops.input("mask", [BATCH, 1, 4, 5], "bool");
    const output = ops.attention(q, k, v, mask, true);
    assert.deepEqual(output.shape, [BATCH, 4, 2, 6]);
    assert.equal(output.node.attrs.causal, true);
    // Without a mask, one that allows everything: a single true.
    const unmasked = ops.attention(q, k, v);
    assert.deepEqual([unmasked.node.inputs[3].shape, unmasked.node.attrs.causal], [[], false]);
    assert.equal(ops.attention(ops.cast(q, "float16"), ops.cast(k, "float16"), ops.cast(v, "float16")).dtype, "float16");
    // The gradients of each sample's query, key and value, one after the other.
    const all = ops.attentionGrad(q, k, v, mask, output, output, true);
    assert.deepEqual([all.shape, all.dtype], [[BATCH, 4 * 2 * 3 + 5 * 2 * 3 + 5 * 2 * 6], "float32"]);
    const half = (x) => ops.cast(x, "float16");
    for (const name of ["attention", "attentionGrad"]) {
        assert.equal(typeof getOp(name).decompose, "function", name);
        assert.equal(hasReferenceKernel(name), false, name);
    }
    assert.throws(() => ops.attention(ops.input("flat", [BATCH, 4, 6]), k, v), /the query must be \[batch, length, heads, size\], but it is \[batch, 4, 6\]/);
    assert.throws(() => ops.attention(q, ops.input("narrow", [BATCH, 5, 2, 2]), v), /do not fit together/);
    assert.throws(() => ops.attention(q, k, ops.input("short", [BATCH, 4, 2, 6])), /do not fit together/);
    assert.throws(() => ops.attention(q, k, v, ops.input("wrong", [BATCH, 1, 5, 4], "bool")), /the mask, \[batch, 1, 5, 4\], does not broadcast to the scores \[batch, heads, steps, positions\], \[batch, 2, 4, 5\]/);
    assert.throws(() => ops.attention(q, k, v, ops.input("numbers", [5])), /takes a mask of bools, but it is float32/);
    assert.throws(() => ops.attention(q, half(k), v), /a query, key and value of one float dtype, but got float32, float16 and float32/);
    assert.throws(() => ops.attention(ops.input("ints", [BATCH, 4, 2, 3], "int32"), k, v), /one float dtype/);
    assert.throws(() => ops.attentionGrad(q, k, v, mask, output, ops.input("few", [BATCH, 4, 2, 2])), /the gradient must be \[batch, 4, 2, 6\], but it is \[batch, 4, 2, 2\]/);
});

test("attentionDropout and its gradient: their shapes and dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const q = ops.input("q", [BATCH, 4, 2, 3]);
    const k = ops.input("k", [BATCH, 5, 2, 3]);
    const v = ops.input("v", [BATCH, 5, 2, 6]);
    const mask = ops.input("mask", [BATCH, 1, 4, 5], "bool");
    const step = ops.input("step", [], "uint32");
    const output = ops.attentionDropout(q, k, v, mask, step, true, 0.25, 7, "heads");
    assert.deepEqual([output.shape, output.dtype], [[BATCH, 4, 2, 6], "float32"]);
    assert.deepEqual(output.node.attrs, { "causal": true, "rate": 0.25, "seed": 7, "stream": "heads" });
    // Without a mask, one that allows everything; the seed and the stream at their defaults.
    const unmasked = ops.attentionDropout(q, k, v, null, step, false, 0.1);
    assert.deepEqual([unmasked.node.inputs[3].shape, unmasked.node.attrs.seed, unmasked.node.attrs.stream], [[], 0, ""]);
    const all = ops.attentionDropoutGrad(q, k, v, mask, step, output, output, true, 0.25, 7, "heads");
    assert.deepEqual([all.shape, all.dtype], [[BATCH, 4 * 2 * 3 + 5 * 2 * 3 + 5 * 2 * 6], "float32"]);
    for (const name of ["attentionDropout", "attentionDropoutGrad"]) {
        assert.equal(typeof getOp(name).decompose, "function", name);
        assert.equal(hasReferenceKernel(name), false, name);
    }
    assert.throws(() => ops.attentionDropout(q, k, v, mask, step, false, 1), /the rate must be from 0 up to, but not including, 1, but it is 1/);
    assert.throws(() => ops.attentionDropout(q, k, v, mask, step, false, -0.5), /the rate must be from 0/);
    assert.throws(() => ops.attentionDropout(q, k, v, mask, step, false), /rate/);
    assert.throws(() => ops.attentionDropout(q, k, v, mask, step, false, 0.1, -1), /The seed of attentionDropout must be an integer/);
    assert.throws(() => ops.attentionDropout(q, k, v, mask, ops.input("steps", [2], "uint32"), false, 0.1), /takes the step as a scalar, but got shape \[2\]/);
    assert.throws(() => ops.attentionDropout(q, k, v, mask, ops.input("int", [], "int32"), false, 0.1), /takes the step as uint32, not int32/);
    assert.throws(() => ops.attentionDropout(q, ops.input("narrow", [BATCH, 5, 2, 2]), v, mask, step, false, 0.1), /attentionDropout: the query .* do not fit together/);
    assert.throws(() => ops.attentionDropoutGrad(q, k, v, mask, step, output, ops.input("few", [BATCH, 4, 2, 2]), false, 0.1), /attentionDropoutGrad: the gradient must be \[batch, 4, 2, 6\], but it is \[batch, 4, 2, 2\]/);
});

test("attentionDropout has a gradient of its own where attention does, and its decomposition's elsewhere", () => {
    const sequences = (keyDim) => [[BATCH, 8, 4, keyDim], [BATCH, 8, 4, keyDim], [BATCH, 8, 4, keyDim]];
    const gradientOps = (keyDim) => {
        const { graph, ops } = newGraph();
        const [q, k, v] = sequences(keyDim).map((shape, index) => ops.input(`x${index}`, shape));
        const before = graph.nodes.length;
        gradients(graph, ops, ops.reduceSum(ops.attentionDropout(q, k, v, null, ops.input("step", [], "uint32"), true, 0.1)), [q, k, v]);
        return new Set(graph.nodes.slice(before).map((node) => node.op));
    };
    const fused = gradientOps(16);
    assert.ok(fused.has("attentionDropoutGrad") && !fused.has("softmax") && !fused.has("randomUniform"), [...fused].join(", "));
    const decomposed = gradientOps(64);
    assert.ok(!decomposed.has("attentionDropoutGrad") && decomposed.has("softmax"), [...decomposed].join(", "));
});

test("attention is one op with a gradient of its own where it can be, and its decomposition elsewhere; the row kernels pay where fusesWell() says", () => {
    // [batch, length, heads, size] of query, key and value.
    const sequences = (steps, positions, keyDim, valueDim = keyDim) => [[BATCH, steps, 4, keyDim], [BATCH, positions, 4, keyDim], [BATCH, positions, 4, valueDim]];
    // One op: heads of up to 64 numbers at any length; 16-bit ones of a multiple of 16.
    assert.equal(oneOp("float32", ...sequences(64, 64, 64)), true, "wide heads, short sequences");
    assert.equal(oneOp("float64", ...sequences(6, 9, 64, 8)), true);
    assert.equal(oneOp("float32", ...sequences(64, 64, 65)), false, "too wide");
    assert.equal(oneOp("float32", ...sequences(4, 0, 16)), false, "no positions");
    assert.equal(oneOp("bfloat16", ...sequences(64, 64, 24)), false, "not a multiple of 16");
    assert.equal(oneOp("int32", ...sequences(64, 64, 16)), false, "a dtype the kernels do not take");
    // The row kernels: heads of up to 32, or up to 64 over 2^20 pairs.
    assert.equal(fusesWell("float32", ...sequences(64, 64, 16)), true);
    assert.equal(fusesWell("float64", ...sequences(6, 9, 32, 8)), true);
    assert.equal(fusesWell("float32", ...sequences(64, 64, 64)), false, "wide heads, short sequences");
    assert.equal(fusesWell("float32", ...sequences(1024, 1024, 64)), true, "wide heads, long sequences");
    assert.equal(fusesWell("float32", ...sequences(4096, 4096, 128)), false, "too wide");
    // 16-bit floats with heads of a multiple of 16, up to 64: the matrix units' kernels.
    assert.equal(fusesWell("float16", ...sequences(64, 64, 16)), true);
    assert.equal(fusesWell("bfloat16", ...sequences(64, 64, 64, 32)), true);
    assert.equal(fusesWell("bfloat16", ...sequences(64, 64, 24)), false, "not a multiple of 16");
    assert.equal(fusesWell("float16", ...sequences(1024, 1024, 128)), false, "too wide");
    assert.equal(fusesWell("int32", ...sequences(64, 64, 16)), false, "a dtype the kernels do not take");
    // The gradient: the ops of attention's gradient, or the decomposition's.
    const gradientOps = (keyDim) => {
        const { graph, ops } = newGraph();
        const [q, k, v] = sequences(8, 8, keyDim).map((shape, index) => ops.input(`x${index}`, shape));
        const before = graph.nodes.length;
        gradients(graph, ops, ops.reduceSum(ops.attention(q, k, v, null, true)), [q, k, v]);
        return new Set(graph.nodes.slice(before).map((node) => node.op));
    };
    for (const keyDim of [16, 64]) {
        const fused = gradientOps(keyDim);
        assert.ok(fused.has("attentionGrad") && !fused.has("softmax"), [...fused].join(", "));
    }
    const decomposed = gradientOps(80);
    assert.ok(!decomposed.has("attentionGrad") && decomposed.has("softmax"), [...decomposed].join(", "));
});

test("lstm, gru and their gradients: their shapes and dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const projected = ops.input("projected", [BATCH, 5, 8]);
    const recurrent = ops.input("recurrent", [2, 8]);
    const mask = ops.input("mask", [BATCH, 5], "bool");
    // An LSTM's output and cell after every step, side by side.
    const output = ops.lstm(projected, recurrent, mask, true, "relu", "hardSigmoid");
    assert.deepEqual([output.shape, output.dtype], [[BATCH, 5, 4], "float32"]);
    assert.deepEqual(output.node.attrs, { "reverse": true, "activation": "relu", "recurrentActivation": "hardSigmoid", "productDType": null, "accumulate": "float64" });
    // Without a mask, one that allows every step: a single true; Keras's activations.
    const unmasked = ops.lstm(projected, recurrent);
    assert.deepEqual([unmasked.node.inputs[2].shape, unmasked.node.attrs.reverse, unmasked.node.attrs.activation, unmasked.node.attrs.recurrentActivation], [[], false, "tanh", "sigmoid"]);
    const parts = ops.input("parts", [BATCH, 5, 6]);
    const kernel = ops.input("kernel", [2, 6]);
    const bias = ops.input("bias", [6]);
    const state = ops.gru(parts, kernel, bias, mask);
    assert.deepEqual([state.shape, state.dtype], [[BATCH, 5, 2], "float32"]);
    const brain = (x) => ops.cast(x, "bfloat16");
    assert.equal(ops.lstm(brain(projected), brain(recurrent)).dtype, "bfloat16");
    assert.equal(ops.gru(ops.cast(parts, "float64"), ops.cast(kernel, "float64"), ops.cast(bias, "float64")).dtype, "float64");
    // The gradient of the input's part of every gate; a GRU's of the state's part too, after it;
    // of bfloat16 in float32, as autodiff keeps a packed dtype's gradient.
    assert.deepEqual([ops.lstmGrad(projected, recurrent, mask, output, output).shape, ops.gruGrad(parts, kernel, bias, mask, state, state).shape], [[BATCH, 5, 8], [BATCH, 5, 12]]);
    const half = ops.lstm(brain(projected), brain(recurrent));
    const all = ops.constant(1, [], "bool");
    assert.equal(ops.lstmGrad(brain(projected), brain(recurrent), all, half, half).dtype, "float32");
    assert.equal(ops.lstmGrad(brain(projected), brain(recurrent), all, half, ops.cast(half, "float32")).dtype, "float32");
    for (const name of ["lstm", "gru", "lstmGrad", "gruGrad"]) {
        assert.equal(typeof getOp(name).decompose, "function", name);
        assert.equal(hasReferenceKernel(name), false, name);
    }
    assert.throws(() => ops.lstm(ops.input("flat", [BATCH, 8]), recurrent), /lstm: the input's part of the gates must be \[batch, steps, 4 \* units\] of one step or more, but it is \[batch, 8\]/);
    assert.throws(() => ops.lstm(ops.input("odd", [BATCH, 5, 6]), recurrent), /must be \[batch, steps, 4 \* units\] of one step or more, but it is \[batch, 5, 6\]/);
    assert.throws(() => ops.lstm(ops.input("none", [BATCH, 0, 8]), recurrent), /of one step or more, but it is \[batch, 0, 8\]/);
    assert.throws(() => ops.gru(ops.input("batched", [2, BATCH, 6]), kernel, bias), /gru: the input's part of the gates must be \[batch, steps, 3 \* units\]/);
    assert.throws(() => ops.lstm(projected, ops.input("wide", [3, 8])), /lstm: the recurrent kernel must be \[2, 8\] \(units, 4 \* units\), but it is \[3, 8\]/);
    assert.throws(() => ops.lstm(projected, recurrent, ops.input("long", [BATCH, 6], "bool")), /lstm: the mask must be \[batch, 5\] \(batch, steps\) or one bool, but it is \[batch, 6\]/);
    assert.throws(() => ops.lstm(projected, recurrent, ops.input("numbers", [BATCH, 5])), /lstm takes a mask of bools, but it is float32/);
    assert.throws(() => ops.gru(parts, kernel, ops.input("short", [3]), mask), /gru: the recurrent bias must be \[6\], but it is \[3\]/);
    assert.throws(() => ops.lstm(projected, recurrent, mask, false, "leakyRelu"), /lstm: "activation" must be one of linear, relu, sigmoid, tanh, .*, not "leakyRelu"/);
    assert.throws(() => ops.gru(parts, kernel, bias, mask, false, "tanh", "softmax"), /gru: "recurrentActivation" must be one of/);
    // The products in a 16-bit dtype of wider values, as a precision plan has them, or in the values' own.
    assert.equal(ops.lstm(projected, recurrent, mask, false, "tanh", "sigmoid", "bfloat16").dtype, "float32");
    assert.equal(ops.lstm(brain(projected), brain(recurrent), mask, false, "tanh", "sigmoid", "bfloat16").dtype, "bfloat16");
    assert.throws(() => ops.lstm(projected, recurrent, mask, false, "tanh", "sigmoid", "int8"), /lstm: the products calculate in the values' dtype, or in float16 or bfloat16 where the values are float32 or float64, not in int8 where they are float32/);
    assert.throws(() => ops.lstm(projected, recurrent, mask, false, "tanh", "sigmoid", "float64"), /not in float64 where they are float32/);
    assert.throws(() => ops.gru(brain(parts), brain(kernel), brain(bias), mask, false, "tanh", "sigmoid", "float16"), /gru: the products .* not in float16 where they are bfloat16/);
    assert.throws(() => ops.lstmGrad(brain(projected), brain(recurrent), all, half, half, false, "tanh", "sigmoid", "float32"), /lstmGrad: the products .* not in float32 where they are bfloat16/);
    assert.throws(() => ops.lstm(projected, recurrent, mask, false, "tanh", "sigmoid", null, "float16"), /lstm: "accumulate" must be "float64" or "float32", not "float16"/);
    assert.throws(() => ops.lstm(projected, ops.cast(recurrent, "float16")), /lstm takes values of one dtype of float16, bfloat16, float32, float64, but got float32, float16/);
    assert.throws(() => ops.gru(ops.input("ints", [BATCH, 5, 6], "int32"), ops.cast(kernel, "int32"), ops.cast(bias, "int32")), /gru takes values of one dtype of float16, bfloat16, float32, float64, but got int32, int32, int32/);
    assert.throws(() => ops.lstmGrad(projected, recurrent, mask, output, ops.input("few", [BATCH, 5, 2])), /lstmGrad: the gradient must be \[batch, 5, 4\], as the op's result, but it is \[batch, 5, 2\]/);
    assert.throws(() => ops.gruGrad(parts, kernel, bias, mask, output, state), /gruGrad: the result must be \[batch, 5, 2\], as the op's result, but it is \[batch, 5, 4\]/);
    assert.throws(() => ops.lstmGrad(projected, recurrent, mask, output, ops.cast(output, "float16")), /lstmGrad takes a gradient of float32, as its values, but it is float16/);
    assert.throws(() => ops.lstmGrad(brain(projected), brain(recurrent), all, half, ops.cast(half, "float64")), /lstmGrad takes a gradient of bfloat16 or float32, as its values, but it is float64/);
});

test("quantize, dequantize and quantizedMatmul: their shapes and dtypes, and what they refuse", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 3]);
    const scale = ops.input("scale", [3]);
    const codes = ops.quantize(x, scale, "int8");
    assert.deepEqual(codes.shape, [BATCH, 4, 3]);
    assert.equal(codes.dtype, "int8");
    assert.deepEqual(codes.node.attrs, { "dtype": "int8" });
    assert.equal(ops.quantize(x, ops.constant(0.5, []), "int4").dtype, "int4");
    assert.equal(ops.quantize(ops.cast(x, "float16"), ops.input("halfScale", [1, 3], "float16"), "uint8").dtype, "uint8");
    const values = ops.dequantize(codes, scale);
    assert.deepEqual(values.shape, [BATCH, 4, 3]);
    assert.equal(values.dtype, "float32");
    assert.equal(ops.dequantize(ops.cast(codes, "int4"), ops.input("wideScale", [4, 1], "float64")).dtype, "float64");
    const a = ops.input("a", [BATCH, 5], "int8");
    const b = ops.input("b", [5, 3], "int4");
    const product = ops.quantizedMatmul(a, ops.input("rows", [BATCH, 1]), b, scale);
    assert.deepEqual(product.shape, [BATCH, 3]);
    assert.equal(product.dtype, "float32");
    assert.deepEqual(ops.quantizedMatmul(a, ops.constant(1, []), b, ops.constant([1, 2, 3], [1, 3])).shape, [BATCH, 3]);
    // quantize is element-wise and has no gradient; the other two are what their decompositions
    // compute.
    assert.equal(getOp("quantize").elementwise, true);
    assert.equal(hasReferenceKernel("quantize"), true);
    for (const name of ["dequantize", "quantizedMatmul"]) {
        assert.equal(typeof getOp(name).decompose, "function", name);
        assert.equal(hasReferenceKernel(name), false, name);
    }

    assert.throws(() => ops.quantize(x, ops.input("long", [4]), "int8"), /quantize: the scale, \[4\], does not broadcast to \[batch, 4, 3\]/);
    assert.throws(() => ops.quantize(codes, scale, "int8"), /quantize: x must be of a float dtype, not int8/);
    assert.throws(() => ops.quantize(x, ops.input("intScale", [3], "int32"), "int8"), /quantize: the scale must be of a float dtype, not int32/);
    assert.throws(() => ops.quantize(x, scale, "float16"), /quantize: the codes must be of an integer dtype, not float16/);
    assert.throws(() => ops.quantize(x, scale, "bool"), /quantize: the codes must be of an integer dtype, not bool/);
    assert.throws(() => ops.dequantize(x, scale), /dequantize: the codes must be of an integer dtype, not float32/);
    assert.throws(() => ops.dequantize(codes, ops.cast(scale, "int8")), /dequantize: the scale must be of a float dtype, not int8/);
    assert.throws(() => ops.dequantize(codes, ops.input("tall", [2, 4, 3])), /dequantize: the scale, \[2, 4, 3\], does not broadcast/);
    assert.throws(() => ops.quantizedMatmul(a, scale, b, scale), /the scale of a, \[3\], does not broadcast to \[batch, 1\]/);
    assert.throws(() => ops.quantizedMatmul(a, ops.constant(1, []), b, ops.input("five", [5])), /the scale of b, \[5\], does not broadcast to \[1, 3\]/);
    assert.throws(() => ops.quantizedMatmul(ops.cast(a, "float32"), ops.constant(1, []), b, scale), /quantizedMatmul: a must be of an integer dtype, not float32/);
    assert.throws(() => ops.quantizedMatmul(a, ops.constant(1, []), b, ops.cast(scale, "float64")), /quantizedMatmul takes scales of one dtype, but got float32 and float64/);
    assert.throws(() => ops.quantizedMatmul(a, ops.constant(1, []), ops.input("short", [4, 3], "int8"), scale), /matmul/);
});

test("dequantizedMatmul and dequantizedDense: the shapes and dtypes of their decompositions, and what they refuse", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 3, 5]);
    const codes = ops.input("codes", [5, 4], "int4");
    const scale = ops.input("scale", [4]);
    const product = ops.dequantizedMatmul(x, codes, scale);
    assert.deepEqual(product.shape, [BATCH, 3, 4]);
    assert.equal(product.dtype, "float32");
    const layer = ops.dequantizedDense(x, codes, ops.constant(0.5, []), ops.input("bias", [4]), "relu");
    assert.deepEqual(layer.shape, [BATCH, 3, 4]);
    assert.deepEqual(layer.node.attrs, { "activation": "relu", "accumulate": "float64" });
    for (const name of ["dequantizedMatmul", "dequantizedDense"]) {
        assert.equal(typeof getOp(name).decompose, "function", name);
        assert.equal(hasReferenceKernel(name), false, name);
    }
    assert.throws(() => ops.dequantizedMatmul(x, ops.input("batched", [2, 5, 4], "int8"), scale), /dequantizedMatmul takes codes of a matrix, \[inner, columns\], but got \[2, 5, 4\]/);
    assert.throws(() => ops.dequantizedMatmul(x, ops.cast(codes, "float32"), scale), /dequantize: the codes must be of an integer dtype, not float32/);
    assert.throws(() => ops.dequantizedMatmul(x, codes, ops.input("rows", [5])), /dequantize: the scale, \[5\], does not broadcast to \[5, 4\]/);
    assert.throws(() => ops.dequantizedDense(x, codes, scale, ops.input("short", [3])), /dense takes a bias of one value per unit, \[4\]/);
});

test("fakeQuantize and scaled weights: shapes, dtypes, reads, and what they refuse", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4, 3]);
    const rounded = ops.fakeQuantize(x, "int8");
    assert.deepEqual(rounded.shape, [4, 3]);
    assert.equal(rounded.dtype, "float32");
    assert.deepEqual(rounded.node.attrs, { "dtype": "int8" });
    assert.equal(ops.fakeQuantize(ops.cast(x, "float64"), "int4").dtype, "float64");
    assert.deepEqual(ops.fakeQuantize(ops.input("images", [BATCH, 3, 3, 2]), "int4").shape, [BATCH, 3, 3, 2]);
    // Composite, with a gradient rule of its own: the incoming gradient, straight through.
    assert.equal(typeof getOp("fakeQuantize").decompose, "function");
    assert.equal(typeof getOp("fakeQuantize").grad, "function");
    assert.equal(hasReferenceKernel("fakeQuantize"), false);

    assert.throws(() => ops.fakeQuantize(ops.input("vector", [3]), "int8"), /fakeQuantize: x must have two dimensions or more, for a scale per channel of its last axis, but has shape \[3\]/);
    assert.throws(() => ops.fakeQuantize(x, "uint8"), /fakeQuantize: the codes must be of a signed integer dtype of 2 bits or more, not uint8/);
    assert.throws(() => ops.fakeQuantize(x, "float16"), /the codes must be of a signed integer dtype of 2 bits or more, not float16/);
    assert.throws(() => ops.fakeQuantize(x, "int1"), /not int1/);
    assert.throws(() => ops.fakeQuantize(ops.cast(x, "bfloat16"), "int8"), /fakeQuantize: the values must be of a native float dtype \(float16, float32 or float64\), not bfloat16/);
    assert.throws(() => ops.fakeQuantize(ops.cast(x, "int32"), "int8"), /the values must be of a native float dtype .*, not int32/);

    // A scaled weight, an integer kept in a float: a read rounds its master with fakeQuantize,
    // and a read of masters gives the master as it is.
    const weight = graph.addVariable("weight", [4, 3], { "dtype": "int4", "masterDType": "float32" });
    const read = ops.read(weight);
    assert.equal(read.node.op, "fakeQuantize");
    assert.deepEqual(read.node.attrs, { "dtype": "int4" });
    assert.equal(read.dtype, "float32");
    assert.equal(read.node.inputs[0].node.op, "read");
    graph.masterReads = true;
    assert.equal(ops.read(weight).node.op, "read");
    graph.masterReads = false;
    assert.ok(graph.addVariable("wide", [2, 2, 3], { "dtype": "int8", "masterDType": "float64", "trainable": false }));
    assert.throws(() => graph.addVariable("unsigned", [4, 3], { "dtype": "uint8", "masterDType": "float32" }), /Variable "unsigned" of uint8 kept in float32 would be a scaled weight, but the codes must be of a signed integer dtype/);
    assert.throws(() => graph.addVariable("row", [3], { "dtype": "int8", "masterDType": "float32" }), /Variable "row" .* but it needs two dimensions or more, for a scale per channel of its last axis/);
    assert.throws(() => graph.addVariable("packed", [4, 3], { "dtype": "int8", "masterDType": "bfloat16" }), /but the values must be of a native float dtype/);
    assert.throws(() => graph.addVariable("backwards", [4, 3], { "dtype": "float32", "masterDType": "int8" }), /master weights are for floats \(and scaled weights, of a signed integer kept in a float\), but the variable is float32 and its master int8/);
});

test("matmulTransposed: the shape and dtype of a product of transposes", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 6]);
    const g = ops.input("g", [BATCH, 4]);
    // x^T g, and g W^T: the gradients of a Dense layer.
    assert.deepEqual(ops.matmulTransposed(x, g, [1, 0], null).shape, [6, 4]);
    assert.deepEqual(ops.matmulTransposed(g, ops.input("w", [6, 4]), null, [1, 0]).shape, [BATCH, 6]);
    // Attention's scores, from [batch, steps, heads, size].
    const q = ops.input("q", [BATCH, 5, 2, 3]);
    const k = ops.input("k", [BATCH, 7, 2, 3]);
    assert.deepEqual(ops.matmulTransposed(q, k, [0, 2, 1, 3], [0, 2, 3, 1]).shape, [BATCH, 2, 5, 7]);
    assert.equal(ops.matmulTransposed(ops.input("i", [3, 2], "int32"), ops.input("j", [3, 4], "int32"), [1, 0]).dtype, "int32");
    assert.throws(() => ops.matmulTransposed(x, g, [0, 0], null), /each of the 2 dimensions once/);
    assert.throws(() => ops.matmulTransposed(x, g, null, null), /matmul|inner|6|4/);
});

test("reduceMaxGrad: the gradient of reduceMax has x's shape and the gradient's dtype", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 6]);
    const y = ops.reduceMax(x, [2]);
    assert.deepEqual(ops.reduceMaxGrad(x, y, y, [2]).shape, [BATCH, 4, 6]);
    const kept = ops.reduceMax(x, [1, 2], true);
    assert.deepEqual(ops.reduceMaxGrad(x, kept, kept, [1, 2], true).shape, [BATCH, 4, 6]);
    assert.equal(ops.reduceMaxGrad(x, y, ops.cast(y, "float64"), [2]).dtype, "float64");
    assert.throws(() => ops.reduceMaxGrad(x, y, kept, [2]), /g must have the shape of x reduced, \[batch, 4\], but has \[batch, 1, 1\]/);
});

test("maxPoolGrad: the gradient of maxPool has x's shape and the gradient's dtype, widened if packed", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 7, 8, 3]);
    const y = ops.maxPool(x, [3, 3], [2, 2], "same");
    assert.deepEqual(ops.maxPoolGrad(x, y, y, [3, 3], [2, 2], "same").shape, [BATCH, 7, 8, 3]);
    assert.equal(ops.maxPoolGrad(x, y, ops.cast(y, "float64"), [3, 3], [2, 2], "same").dtype, "float64");
    assert.equal(ops.maxPoolGrad(x, y, ops.cast(y, "bfloat16"), [3, 3], [2, 2], "same").dtype, "float32");
    assert.equal(ops.maxPoolGrad(x, y, ops.cast(y, "int32"), [3, 3], [2, 2], "same").dtype, "float32");
    const sequence = ops.input("sequence", [BATCH, 9, 2]);
    const pooled = ops.maxPool(sequence, [3], [2]);
    assert.deepEqual(ops.maxPoolGrad(sequence, pooled, pooled, [3], [2]).shape, [BATCH, 9, 2]);
    assert.throws(() => ops.maxPoolGrad(x, y, y, [3, 3]), /y must have the shape of x pooled, \[batch, 2, 2, 3\], but has \[batch, 4, 4, 3\]/);
    assert.throws(() => ops.maxPoolGrad(sequence, pooled, ops.reshape(pooled, [BATCH, 2, 4]), [3], [2]), /g must have the shape of x pooled/);
    const ints = ops.input("ints", [1, 4, 2], "int32");
    const largest = ops.maxPool(ints, [2]);
    assert.throws(() => ops.maxPoolGrad(ints, largest, ops.cast(largest, "float32"), [2]), /x must be of a float dtype/);
});

test("dense and conv2dBias: the shapes and dtypes of the layers they stand for", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 6]);
    const kernel = ops.input("kernel", [6, 4]);
    const bias = ops.input("bias", [4]);
    assert.deepEqual(ops.dense(x, kernel, bias).shape, [BATCH, 4]);
    assert.equal(ops.dense(x, kernel, bias, "relu").node.attrs.activation, "relu");
    const image = ops.input("image", [BATCH, 8, 8, 3]);
    const filters = ops.input("filters", [3, 3, 3, 4]);
    assert.deepEqual(ops.conv2dBias(image, filters, bias, [2, 2], "same", "relu").shape, [BATCH, 4, 4, 4]);
    assert.equal(ops.dense(ops.input("ints", [2, 6], "int8"), ops.input("intKernel", [6, 4], "int8"), ops.input("intBias", [4], "int8")).dtype, "int8");
    assert.throws(() => ops.dense(x, kernel, ops.input("wide", [1, 4])), /a bias of one value per unit, \[4\], but got \[1, 4\]/);
    assert.throws(() => ops.dense(x, kernel, bias, "tanh"), /the activation must be "linear" or "relu", not "tanh"/);
    assert.throws(() => ops.dense(x, ops.input("tall", [5, 4]), bias), /matmul|5/);
    assert.throws(() => ops.conv2dBias(image, filters, bias, [1, 1], "full"), /"valid" or "same", not "full"/);
});
