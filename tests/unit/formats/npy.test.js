// NumPy's files (src/formats/npy.js, src/model/npy/): the .npy files NumPy writes (npy-fixtures.js:
// every dtype read, either byte order, Fortran order, header version 2.0) read by readTensors(),
// .npz files of np.savez and np.savez_compressed, an .npz written by writeTensors() read back,
// importWeights() of an .npz; and what is refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { readNpy, writeNpy } from "../../../src/formats/npy.js";
import { BIG_INT32, BOOL, COMPRESSED, FLOAT32, FORTRAN, HALF, INT64, SAVEZ, VERSION2 } from "./npy-fixtures.js";

const bytesOf = (text) => Uint8Array.from(atob(text), (character) => character.charCodeAt(0));
const valuesOf = async (tensor) => {
    const values = [...await tensor.data()];
    tensor.dispose();
    return values;
};

test(".npy files as NumPy writes them: every dtype read, either byte order, Fortran order, header 2.0", async () => {
    const read = async (text) => (await gw.data.readTensors(bytesOf(text))).tensors.array;
    const float32 = await read(FLOAT32);
    assert.deepEqual([float32.dtype, float32.shape], ["float32", [2, 3]]);
    assert.deepEqual(await valuesOf(float32), [0, 0.25, 0.5, 0.75, 1, 1.25]);
    assert.deepEqual(await valuesOf(await read(BIG_INT32)), [1, -2, 3]);
    // Fortran order is transposed into ours: element [i, j] is i * 3 + j.
    assert.deepEqual(await valuesOf(await read(FORTRAN)), [0, 1, 2, 3, 4, 5]);
    assert.deepEqual(await valuesOf(await read(BOOL)), [1, 0, 1]);
    const narrowed = await read(INT64);
    assert.equal(narrowed.dtype, "int32");
    assert.deepEqual(await valuesOf(narrowed), [7, -8]);
    assert.deepEqual(readNpy(bytesOf(HALF)).values, Float32Array.of(0.5, -2, 65504));
    assert.deepEqual(await valuesOf(await read(VERSION2)), [1.5]);
    assert.throws(() => readNpy(Uint8Array.from("\u0093NUMPY\u0001\u0000\u0010\u0000{'descr': '<c8'}", (character) => character.charCodeAt(0))), /damaged|not read/);
});

test(".npz files of np.savez and np.savez_compressed; one written by writeTensors() reads back; importWeights() of one", async () => {
    const { tensors } = await gw.data.readTensors(bytesOf(SAVEZ));
    assert.deepEqual(Object.keys(tensors).sort(), ["bias", "kernel"]);
    assert.deepEqual(await valuesOf(tensors.bias), [1, 2]);
    assert.deepEqual(await valuesOf(tensors.kernel), [1, 1, 1, 1]);
    assert.deepEqual(await valuesOf((await gw.data.readTensors(bytesOf(COMPRESSED))).tensors.kernel), [3, 3, 3, 3]);
    // Written here: every dtype NumPy has, read back as written.
    const written = {
        "weights": new gw.data.Tensor(Float32Array.of(1.5, -2), [2]),
        "half": new gw.data.Tensor([0.5, 3], [2], { "dtype": "float16" }),
        "counts": new gw.data.Tensor(Int32Array.of(-7, 8, 9), [3, 1], { "dtype": "int32" }),
        "flags": new gw.data.Tensor(Uint8Array.of(1, 0), [2], { "dtype": "bool" })
    };
    const chunks = [];
    await gw.data.writeTensors((chunk, file) => {
        assert.equal(file, "tensors.npz");
        chunks.push(chunk);
    }, written, { "format": "npz" });
    const back = (await gw.data.readTensors(Uint8Array.from(chunks.flatMap((chunk) => [...chunk])))).tensors;
    for (const [key, tensor] of Object.entries(written)) {
        assert.deepEqual([back[key].dtype, back[key].shape], [tensor.dtype, [...tensor.shape]], key);
        assert.deepEqual(await valuesOf(back[key]), await valuesOf(tensor), key);
    }
    await assert.rejects(gw.data.writeTensors(() => {}, { "x": new gw.data.Tensor([1], [1], { "dtype": "bfloat16" }) }, { "format": "npz" }), /a npz file has no dtype for|has no dtype for bfloat16/);
    // An .npz as weights, in GradWeaver's layout (keys "<layer>.<variable>").
    const input = new gw.layers.Input({ "shape": [2] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2, "name": "dense" }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    const npz = [];
    await gw.data.writeTensors((chunk) => npz.push(chunk), { "dense.kernel": new gw.data.Tensor(Float32Array.of(1, 2, 3, 4), [2, 2]), "dense.bias": new gw.data.Tensor(Float32Array.of(0.5, -0.5), [2]) }, { "format": "npz" });
    await model.importWeights(Uint8Array.from(npz.flatMap((chunk) => [...chunk])));
    const weights = await model.getWeights();
    assert.deepEqual(await valuesOf(weights["dense/kernel"]), [1, 2, 3, 4]);
    assert.deepEqual(await valuesOf(weights["dense/bias"]), [0.5, -0.5]);
    await model.dispose();
    assert.equal(writeNpy("float32", [2], new Uint8Array(8)).length % 64, 8);
});
