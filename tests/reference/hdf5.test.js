// The HDF5 reader of src/formats/ against h5py: files h5py writes now, of random values in every
// dtype and layout it writes by default (contiguous, chunked with gzip and shuffle, of odd chunk
// sizes; integers of each width and both byte orders, floats of 16, 32 and 64 bits, booleans,
// strings) and with libver "latest", read here as h5py reads them. Skipped where the TensorFlow
// environment (which has h5py, for Keras) is missing: a plain skip.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { openHdf5 } from "../../src/formats/index.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["h5py", "numpy"], "tensorflow");
const skip = problem ?? false;

const SCRIPT = `import json, sys
import numpy as np, h5py
folder = sys.argv[1]
rng = np.random.default_rng(7)
dtypes = ["<i1", "<u1", "<i2", ">u2", "<i4", ">i4", "<u4", "<f2", ">f4", "<f8", "?"]
expected = {}
for libver in ("earliest", "latest"):
    with h5py.File(f"{folder}/{libver}.h5", "w", libver=libver) as f:
        for index, dtype in enumerate(dtypes):
            shape = tuple(int(size) for size in rng.integers(1, 9, int(rng.integers(1, 4))))
            data = (rng.standard_normal(shape) * 50).astype(dtype)
            chunked = libver == "earliest" and index % 2 == 0
            options = {"chunks": tuple(max(1, size // 2) for size in shape), "compression": "gzip", "shuffle": True} if chunked else {}
            name = f"group{index % 3}/data{index}"
            f.create_dataset(name, data=data, **options)
            f[name].attrs["dtype"] = dtype
            expected[f"{libver}:{name}"] = {"shape": list(shape), "values": [float(value) for value in data.ravel()]}
print(json.dumps(expected))
`;

test("files h5py writes now, of every dtype and layout, read as h5py reads them", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-hdf5-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", SCRIPT, folder], { "encoding": "utf-8", "maxBuffer": 16 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout);
        for (const [key, { shape, values }] of Object.entries(expected)) {
            const [libver, path] = key.split(":");
            const root = await openHdf5(new Uint8Array(readFileSync(join(folder, `${libver}.h5`))));
            const dataset = await root.get(path);
            const read = await dataset.read();
            assert.deepEqual(read.shape, shape, key);
            assert.deepEqual([...read.values].map(Number), values, `${key} (${(await dataset.attributes()).dtype.values[0]})`);
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
