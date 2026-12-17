// Products finished by the element-wise work after them (src/core/compiler/epilogues.js): which
// products join the fused unit after them, where the joined unit goes and what it reads and writes,
// and a plan's units at a batch size whose kernel does not take the product (units.js's unitsAt()).
// The kernels that run them are the GPUs' (tests/cases/vulkan/finished.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import { finishProducts } from "../../../src/core/compiler/epilogues.js";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { unitsAt } from "../../../src/core/runtime/executable/units.js";
import { newGraph } from "../../helpers/helpers.js";

const PRODUCTS = new Set(["matmul", "matmulTransposed"]);
const finishAll = (product) => PRODUCTS.has(product.op);

// A dense layer with its bias and relu, and a residual added after it.
function denseProgram(extraFetches = (values) => values) {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const kernel = ops.input("kernel", [4, 4]);
    const product = ops.matmul(x, kernel);
    const hidden = ops.add(ops.relu(ops.add(product, ops.input("bias", [4]))), x);
    return { graph, "program": fuse(buildProgram(graph, { "fetches": extraFetches([hidden], product) }), () => true) };
}

test("a product whose result one fused unit alone reads joins it, in its place, reading the product's inputs then the group's others", () => {
    const { program } = denseProgram();
    const [product, group] = program.instructions;
    const finished = finishProducts(program, finishAll);
    assert.equal(finished.instructions.length, 1);
    const [unit] = finished.instructions;
    assert.equal(unit.fused, true);
    assert.equal(unit.product, product);
    assert.equal(unit.group, group);
    assert.deepEqual(unit.members.map((member) => member.op), ["add", "relu", "add"]);
    assert.deepEqual(unit.inputs, [...product.inputs, ...group.inputs.filter((input) => input !== product.output)]);
    assert.deepEqual(unit.outputs, group.outputs);
    assert.ok(!unit.inputs.includes(product.output), "the product's result is never written");
});

test("a product stays apart where its result is fetched, read twice, read by an instruction, or the backend does not finish it", () => {
    const fetched = denseProgram((fetches, product) => [...fetches, product]).program;
    assert.equal(finishProducts(fetched, finishAll), fetched);
    const { graph, ops } = newGraph();
    const product = ops.matmul(ops.input("x", [3, 4]), ops.input("kernel", [4, 4]));
    const twice = fuse(buildProgram(graph, { "fetches": [ops.exp(product), ops.reduceSum(product)] }), () => true);
    assert.equal(finishProducts(twice, finishAll), twice);
    const plain = denseProgram().program;
    assert.equal(finishProducts(plain, () => false), plain);
    // Read by a reduction alone: no fused unit to finish it with.
    const reduced = (() => {
        const built = newGraph();
        const sum = built.ops.reduceSum(built.ops.matmul(built.ops.input("x", [3, 4]), built.ops.input("kernel", [4, 4])));
        return fuse(buildProgram(built.graph, { "fetches": [sum] }), () => true);
    })();
    assert.equal(finishProducts(reduced, finishAll), reduced);
});

test("of two products a fused unit reads, one finishes it, the other stays before it", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3, 4]);
    const first = ops.matmul(x, ops.input("a", [4, 4]));
    const second = ops.matmul(x, ops.input("b", [4, 4]));
    const sum = ops.tanh(ops.add(first, second));
    const program = finishProducts(fuse(buildProgram(graph, { "fetches": [sum] }), () => true), finishAll);
    assert.equal(program.instructions.length, 2);
    const [apart, unit] = program.instructions;
    assert.equal(apart.op, "matmul");
    assert.equal(unit.product.op, "matmul");
    assert.ok(unit.inputs.includes(apart.output), "the other product's result is read");
});

test("a plan runs a finished product and its group apart at a batch size its kernel does not take", () => {
    const { program } = denseProgram();
    const [unit] = finishProducts(program, finishAll).instructions;
    const shapes = program.values.map(() => null);
    const shapeOf = (index) => {
        shapes[index] = program.values[index].shape.map((size) => (size === BATCH ? 8 : size));
        return shapes[index];
    };
    const asked = [];
    const side = (takes) => ({ "device": {}, "generator": { "finishes": (given, values, known) => asked.push(known[given.product.output]) && takes } });
    assert.deepEqual(unitsAt(unit, side(true), program.values, shapeOf, shapes), [unit]);
    assert.deepEqual(unitsAt(unit, side(false), program.values, shapeOf, shapes), [unit.product, unit.group]);
    assert.deepEqual(asked, [[8, 4], [8, 4]], "asked with the product's shapes known");
    const [plain] = program.instructions;
    assert.deepEqual(unitsAt(plain, side(false), program.values, shapeOf, shapes), [plain]);
});
