// The ops that PyTorch code reaches for, against PyTorch's own: takeAlong as torch.gather and
// addAlong as scatter_add_ into zeros, along every axis (one counted from the end), in float32,
// float64 and int32, from a seed. The picks agree bit for bit, and so do the sums of float64 and
// int32 (PyTorch's CPU adds in the order of the indices, as ours does); float32's sums within
// float32's rounding, which ours does once. Steps 10 to 12 of the porting plan
// (docs/plans/2026-12-25-porting-pytorch-models.md) add the sort, the top k, index_reduce_'s
// largest and einsum. One Python run computes every case. PyTorch is optional: where no Python
// has torch the test is skipped (under GRADWEAVER_STRICT it fails: strict.js).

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

const SCRIPT = `import json, sys
import torch
DTYPES = {"float32": torch.float32, "float64": torch.float64, "int32": torch.int32}
results = []
for case in json.load(open(sys.argv[1])):
    x = torch.tensor(case["x"], dtype=DTYPES[case["dtype"]]).reshape(case["shape"])
    index = torch.tensor(case["indices"], dtype=torch.int64).reshape(case["indexShape"])
    if case["op"] == "takeAlong":
        y = torch.gather(x, case["axis"], index)
    else:
        shape = list(case["shape"])
        shape[case["axis"]] = case["size"]
        y = torch.zeros(shape, dtype=x.dtype).scatter_add_(case["axis"], index, x)
    results.append(y.flatten().tolist())
print(json.dumps(results))
`;

function inPyTorch(cases) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-ops-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "cases.json")], { "encoding": "utf8", "timeout": 300000, "maxBuffer": 1 << 26 });
        if (run.status !== 0) {
            throw new Error(`PyTorch failed:\n${run.stderr}`);
        }
        return JSON.parse(run.stdout.trim().split("\n").at(-1));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

// A case's result in the interpreter, the reference.
async function ours({ op, x, shape, dtype, indices, indexShape, axis, size }) {
    const { graph, ops } = newGraph();
    const value = ops.input("x", shape, dtype);
    const at = ops.input("indices", indexShape, "int32");
    const result = op === "takeAlong" ? ops.takeAlong(value, at, axis) : ops.addAlong(value, at, axis, size);
    const [{ values }] = await evaluate(graph, [result], { "feeds": { "x": [x, shape, dtype], "indices": [indices, indexShape, "int32"] } });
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

test("takeAlong and addAlong agree with torch.gather and scatter_add_, along every axis, in float32, float64 and int32", { "skip": problem ?? false }, async () => {
    const results = inPyTorch(CASES);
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
