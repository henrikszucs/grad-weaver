// NumPy's files against NumPy: arrays of every dtype it shares with us, in C and Fortran order and
// either byte order, saved by np.save and np.savez, read here as NumPy reads them; and an .npz
// written by writeTensors() loaded by np.load, every array as written. Skipped where no Python has
// NumPy (CI's PyTorch environment has it): a plain skip.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["numpy"], "pytorch");
const skip = problem ?? false;

const SCRIPT = `import json, sys
import numpy as np
folder, mode = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(8)
if mode == "write":
    expected = {}
    arrays = {}
    for index, dtype in enumerate(["<f4", ">f4", "<f8", "<f2", "|i1", "|u1", "<i2", ">u2", "<i4", "<u4", "?"]):
        data = (rng.standard_normal((3, 4)) * 40).astype(dtype)
        if index % 2:
            data = np.asfortranarray(data)
        np.save(f"{folder}/array{index}.npy", data)
        arrays[f"array{index}"] = data
        expected[f"array{index}"] = [float(value) for value in data.ravel()]
    np.savez(f"{folder}/arrays.npz", **arrays)
    print(json.dumps(expected))
else:
    loaded = np.load(f"{folder}/ours.npz")
    print(json.dumps({key: {"dtype": str(loaded[key].dtype), "shape": list(loaded[key].shape), "values": [float(value) for value in loaded[key].ravel()]} for key in loaded.files}))
`;

const run = (folder, mode) => {
    const ran = spawnSync(PYTHON, ["-c", SCRIPT, folder, mode], { "encoding": "utf-8", "maxBuffer": 16 * 1024 * 1024 });
    assert.equal(ran.status, 0, ran.stderr);
    return JSON.parse(ran.stdout);
};

test("arrays NumPy saves read as NumPy reads them, and an .npz written here loads in NumPy", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-numpy-"));
    try {
        const expected = run(folder, "write");
        const fromNpz = (await gw.data.readTensors(readFileSync(join(folder, "arrays.npz")))).tensors;
        for (const [key, values] of Object.entries(expected)) {
            const { "tensors": { array } } = await gw.data.readTensors(readFileSync(join(folder, `${key}.npy`)));
            assert.deepEqual(array.shape, [3, 4], key);
            assert.deepEqual([...await array.data()].map(Number), values, key);
            assert.deepEqual([...await fromNpz[key].data()].map(Number), values, `${key} of the .npz`);
            array.dispose();
        }
        Object.values(fromNpz).forEach((tensor) => tensor.dispose());
        const ours = {
            "float": new gw.data.Tensor(Float32Array.of(1.25, -2, 1e-3, 7), [2, 2]),
            "double": new gw.data.Tensor(Float64Array.of(Math.PI), [1], { "dtype": "float64" }),
            "small": new gw.data.Tensor(Int8Array.of(-128, 127), [2], { "dtype": "int8" }),
            "yes": new gw.data.Tensor(Uint8Array.of(0, 1, 1), [3], { "dtype": "bool" })
        };
        const chunks = [];
        await gw.data.writeTensors((chunk) => chunks.push(chunk), ours, { "format": "npz" });
        writeFileSync(join(folder, "ours.npz"), Uint8Array.from(chunks.flatMap((chunk) => [...chunk])));
        const loaded = run(folder, "read");
        const dtypes = { "float": "float32", "double": "float64", "small": "int8", "yes": "bool" };
        for (const [key, tensor] of Object.entries(ours)) {
            assert.deepEqual([loaded[key].dtype, loaded[key].shape], [dtypes[key], [...tensor.shape]], key);
            assert.deepEqual(loaded[key].values, [...await tensor.data()].map(Number), key);
            tensor.dispose();
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
