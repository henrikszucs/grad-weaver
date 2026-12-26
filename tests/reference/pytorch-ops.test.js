// The ops that PyTorch code reaches for, against PyTorch's own, along every axis (one counted from
// the end), in float32, float64 and int32, from a seed: takeAlong as torch.gather and addAlong as
// scatter_add_ into zeros, whose picks agree bit for bit, and so do the sums of float64 and int32
// (PyTorch's CPU adds in the order of the indices, as ours does), float32's within float32's
// rounding, which ours does once; argSort and sort as torch.argsort and torch.sort with
// stable=True, argTopK as argsort's first k, and topK as torch.topk's values, bit for bit, with
// ties, NaN, infinities and -0 beside +0, but its zeros (where a -0 and a +0 tie, torch.topk promises
// neither: the PyTorch of CI's runners gave +0 where ours, and 2.14's here, give the first);
// indexMax as index_reduce_ with "amax" into the dtype's smallest, on such values too, bit for bit
// but its zeros (of -0 and +0 PyTorch's CPU keeps the first, ours +0); einsum as torch.einsum on
// the equations that the ONNX import reads and more ("...", none of "->", one operand), int32's bit
// for bit, the floats' within their rounding (PyTorch sums in an order of its own, float32's in
// float32). One Python run computes every case. PyTorch is
// optional: where no Python has torch the test is skipped (under GRADWEAVER_STRICT it fails:
// strict.js).

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { sizeOf } from "../../src/core/graph/shape.js";
import { Random } from "../../src/core/random.js";
import { assertClose, assertSameValues, evaluate, newGraph } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch"], "pytorch");
requireOnStrict("a Python with PyTorch is here", problem);

// Numbers JSON does not hold (NaN, the infinities, -0) go as strings, both ways.
const SPECIALS = { "nan": NaN, "inf": Infinity, "-inf": -Infinity, "-0": -0 };
const sent = (value) => (Number.isNaN(value) ? "nan" : value === Infinity ? "inf" : value === -Infinity ? "-inf" : Object.is(value, -0) ? "-0" : value);
const received = (value) => (typeof value === "string" ? SPECIALS[value] : value);

const SCRIPT = `import json, math, sys
import torch
DTYPES = {"float32": torch.float32, "float64": torch.float64, "int32": torch.int32}
def sent(v):
    if isinstance(v, float) and (v != v or math.isinf(v) or (v == 0 and math.copysign(1, v) < 0)):
        return "nan" if v != v else ("inf" if v > 0 else ("-inf" if v < 0 else "-0"))
    return v
results = []
for case in json.load(open(sys.argv[1])):
    if case["op"] == "einsum":
        operands = [torch.tensor(values, dtype=DTYPES[case["dtype"]]).reshape(shape) for values, shape in case["operands"]]
        results.append([sent(v) for v in torch.einsum(case["equation"], *operands).flatten().tolist()])
        continue
    given = [float(v) if isinstance(v, str) else v for v in case["x"]]
    x = torch.tensor(given, dtype=DTYPES[case["dtype"]]).reshape(case["shape"])
    op, axis = case["op"], case["axis"]
    if op in ("takeAlong", "addAlong"):
        index = torch.tensor(case["indices"], dtype=torch.int64).reshape(case["indexShape"])
    elif op == "indexMax":
        index = torch.tensor(case["indices"], dtype=torch.int64)
    if op == "takeAlong":
        y = torch.gather(x, axis, index)
    elif op == "addAlong":
        shape = list(case["shape"])
        shape[axis] = case["size"]
        y = torch.zeros(shape, dtype=x.dtype).scatter_add_(axis, index, x)
    elif op == "indexMax":
        shape = list(case["shape"])
        shape[axis] = case["size"]
        lowest = float("-inf") if x.is_floating_point() else torch.iinfo(x.dtype).min
        y = torch.full(shape, lowest, dtype=x.dtype).index_reduce_(axis, index, x, "amax", include_self=False)
    elif op == "argSort":
        y = torch.argsort(x, dim=axis, descending=case["descending"], stable=True)
    elif op == "sort":
        y = torch.sort(x, dim=axis, descending=case["descending"], stable=True).values
    elif op == "argTopK":
        y = torch.argsort(x, dim=axis, descending=case["largest"], stable=True).narrow(axis, 0, case["k"])
    else:
        y = torch.topk(x, case["k"], dim=axis, largest=case["largest"], sorted=True).values
    results.append([sent(v) for v in y.flatten().tolist()])
print(json.dumps(results))
`;

function inPyTorch(cases) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-ops-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases.map((item) => (item.x === undefined ? item : { ...item, "x": item.x.map(sent) }))));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "cases.json")], { "encoding": "utf8", "timeout": 300000, "maxBuffer": 1 << 26 });
        if (run.status !== 0) {
            throw new Error(`PyTorch failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout.trim().split("\n").at(-1)).map((values) => values.map(received));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

// A case's result in the interpreter, the reference.
async function ours({ op, x, shape, dtype, indices, indexShape, axis, size, descending, k, largest }) {
    const { graph, ops } = newGraph();
    const value = ops.input("x", shape, dtype);
    const feeds = { "x": [x, shape, dtype] };
    let result;
    if (op === "takeAlong" || op === "addAlong") {
        const at = ops.input("indices", indexShape, "int32");
        feeds.indices = [indices, indexShape, "int32"];
        result = op === "takeAlong" ? ops.takeAlong(value, at, axis) : ops.addAlong(value, at, axis, size);
    } else if (op === "indexMax") {
        const at = ops.input("indices", [indices.length], "int32");
        feeds.indices = [indices, [indices.length], "int32"];
        result = ops.indexMax(value, at, axis, size);
    } else {
        result = op === "argSort" || op === "sort" ? ops[op](value, axis, descending) : ops[op](value, k, axis, largest);
    }
    const [{ values }] = await evaluate(graph, [result], { feeds });
    return values;
}

// An einsum case's result in the interpreter.
async function oursEinsum({ equation, operands, dtype }) {
    const { graph, ops } = newGraph();
    const feeds = {};
    const inputs = operands.map(([values, shape], index) => {
        feeds[`x${index}`] = [values, shape, dtype];
        return ops.input(`x${index}`, shape, dtype);
    });
    const [{ values }] = await evaluate(graph, [ops.einsum(equation, ...inputs)], { feeds });
    return values;
}

const random = new Random(9, "pytorch-ops");
const numbers = (count, dtype) => Array.from({ "length": count }, () => (dtype === "int32" ? random.below(201) - 100 : random.normal()));
const below = (count, limit) => Array.from({ "length": count }, () => random.below(limit));

// Every axis of [3, 5, 4] and the last counted from the end: picks of 6 indices where the axis has
// 5 or fewer, and sums into 4 positions, so that positions take several values or none. Indices
// that name no position are left out: PyTorch refuses them, where ours gives zeros (the unit tests).
const SHAPE = [3, 5, 4];
const CASES = ["float32", "float64", "int32"].flatMap((dtype) => [0, 1, 2, -1].flatMap((axis) => {
    const along = axis < 0 ? axis + SHAPE.length : axis;
    const indexShape = SHAPE.map((size, each) => (each === along ? 6 : size));
    return [
        { "op": "takeAlong", "x": numbers(sizeOf(SHAPE), dtype), "shape": SHAPE, dtype, "indices": below(sizeOf(indexShape), SHAPE[along]), indexShape, axis },
        { "op": "addAlong", "x": numbers(sizeOf(SHAPE), dtype), "shape": SHAPE, dtype, "indices": below(sizeOf(SHAPE), 4), "indexShape": SHAPE, axis, "size": 4 }
    ];
}));

// Values that tie, and for floats NaN, the infinities and -0 beside +0, which every sort orders
// alike; and a long row of many ties.
const SORT_VALUES = { "float32": [-2, -1, -0, 0, 1.5, 2, NaN, Infinity, -Infinity], "float64": [-2, -1, -0, 0, 1.5, 2, NaN, Infinity, -Infinity], "int32": [-3, -1, 0, 2, 7] };
const tied = (count, dtype) => Array.from({ "length": count }, () => SORT_VALUES[dtype][random.below(SORT_VALUES[dtype].length)]);
const SORTS = ["float32", "float64", "int32"].flatMap((dtype) => [0, 1, 2, -1].flatMap((axis) => [false, true].flatMap((flag) => {
    const x = tied(sizeOf(SHAPE), dtype);
    return [
        { "op": "argSort", x, "shape": SHAPE, dtype, axis, "descending": flag },
        { "op": "sort", x, "shape": SHAPE, dtype, axis, "descending": flag },
        { "op": "argTopK", x, "shape": SHAPE, dtype, axis, "k": 2, "largest": flag },
        { "op": "topK", x, "shape": SHAPE, dtype, axis, "k": 2, "largest": flag }
    ];
}))).concat(["argSort", "sort"].map((op) => ({ op, "x": tied(2 * 3000, "float32"), "shape": [2, 3000], "dtype": "float32", "axis": 1, "descending": true })));

// The slices along every axis put into 4 places by a list of indices, so that places take several
// slices or none (which keep the smallest value).
const MAXIMA = ["float32", "float64", "int32"].flatMap((dtype) => [0, 1, 2, -1].map((axis) => {
    const along = axis < 0 ? axis + SHAPE.length : axis;
    return { "op": "indexMax", "x": tied(sizeOf(SHAPE), dtype), "shape": SHAPE, dtype, "indices": below(SHAPE[along], 4), axis, "size": 4 };
}));

// The equations that the ONNX import's tests read (tests/unit/model/onnx-import-ops.test.js, a GPT's
// attention in tests/reference/onnx-import.test.js), and "..." of several widths, none of "->"
// (capitals first), an outer product, a dot product, and one operand.
const EINSUMS = ["float32", "float64", "int32"].flatMap((dtype) => [
    ["bhqd,bhkd->bhqk", [2, 3, 4, 5], [2, 3, 6, 5]],
    ["...qd,...kd->...qk", [2, 3, 4, 5], [2, 3, 6, 5]],
    ["bhqd,bhkd->bkhq", [2, 3, 4, 5], [2, 3, 6, 5]],
    ["bhqk,bhkd->bhqd", [2, 3, 4, 6], [2, 3, 6, 5]],
    ["bhqd->bq", [2, 3, 4, 5]],
    ["...ij,...jk->...ik", [2, 3, 4, 5], [3, 5, 2]],
    ["bij,jk->kbi", [2, 3, 4], [4, 5]],
    ["aj,jB", [2, 3], [3, 4]],
    ["i,j->ij", [3], [4]],
    ["i,i->", [5], [5]],
    ["...ij->ij", [2, 3, 4, 5]],
    ["ba", [2, 3]]
].map(([equation, ...shapes]) => ({ "op": "einsum", equation, dtype, "operands": shapes.map((shape) => [numbers(sizeOf(shape), dtype), shape]) })));

// Every case in one run of Python, made by the first test that needs it.
let computed = null;
const inPyTorchOnce = () => (computed ??= inPyTorch([...CASES, ...SORTS, ...MAXIMA, ...EINSUMS]));

// -0 and +0 as one value, where PyTorch's choice of the two is not ours (the comment at the top).
const zeros = (values) => values.map((value) => (value === 0 ? 0 : value));

test("takeAlong and addAlong agree with torch.gather and scatter_add_, along every axis, in float32, float64 and int32", { "skip": problem ?? false }, async () => {
    const results = inPyTorchOnce();
    for (const [index, item] of CASES.entries()) {
        const values = await ours(item);
        const what = `${item.op} along axis ${item.axis} in ${item.dtype}`;
        if (item.op === "addAlong" && item.dtype === "float32") {
            assertClose(values, results[index], 1e-6);
        } else {
            assertSameValues(values, results[index], what);
        }
    }
});

test("argSort, sort, argTopK and topK agree with torch.argsort and torch.sort (stable=True) and torch.topk, bit for bit", { "skip": problem ?? false }, async () => {
    const results = inPyTorchOnce().slice(CASES.length);
    for (const [index, item] of SORTS.entries()) {
        const how = item.k === undefined ? (item.descending ? "descending" : "ascending") : `k ${item.k}, ${item.largest ? "largest" : "smallest"}`;
        const same = item.op === "topK" ? zeros : (values) => values;
        assertSameValues(same(await ours(item)), same(results[index]), `${item.op} along axis ${item.axis} of ${item.shape.join("x")} in ${item.dtype}, ${how}`);
    }
});

test("indexMax agrees with index_reduce_ (\"amax\", include_self=False) into the dtype's smallest, along every axis", { "skip": problem ?? false }, async () => {
    const results = inPyTorchOnce().slice(CASES.length + SORTS.length);
    for (const [index, item] of MAXIMA.entries()) {
        assertSameValues(zeros(await ours(item)), zeros(results[index]), `indexMax along axis ${item.axis} in ${item.dtype}`);
    }
});

test("einsum agrees with torch.einsum: int32 bit for bit, float64 and float32 within their rounding", { "skip": problem ?? false }, async () => {
    const results = inPyTorchOnce().slice(CASES.length + SORTS.length + MAXIMA.length);
    for (const [index, item] of EINSUMS.entries()) {
        const values = await oursEinsum(item);
        if (item.dtype === "int32") {
            assertSameValues(values, results[index], `einsum "${item.equation}" in int32`);
        } else {
            assertClose(values, results[index], item.dtype === "float64" ? 1e-12 : 1e-6);
        }
    }
});
