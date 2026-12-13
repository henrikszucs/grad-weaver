// Writing PyTorch's files (src/model/torch-file/writer.js) and gw.data.writeTensors(): tensors of every
// dtype a PyTorch file holds written as torch.save(state_dict) writes them and read back as they
// were, safetensors files too; export({ format: "pytorch", weights: "pt" }) and its model.py; and
// what is refused. tests/reference/pytorch-files.test.js has PyTorch read them.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";

const TENSORS = () => ({
    "f": new gw.data.Tensor([1.5, -2, 3, 0.25, 7, -1], [2, 3]),
    "d": new gw.data.Tensor([1, -1e300], [2], { "dtype": "float64" }),
    "h": new gw.data.Tensor([0.5, -1], [2], { "dtype": "float16" }),
    "b": new gw.data.Tensor([1, -3], [2], { "dtype": "bfloat16" }),
    "i": new gw.data.Tensor([-7, 2 ** 31 - 1], [2], { "dtype": "int32" }),
    "s": new gw.data.Tensor([-3, 4], [2], { "dtype": "int16" }),
    "c": new gw.data.Tensor([-128, 127], [2], { "dtype": "int8" }),
    "u8": new gw.data.Tensor([0, 255], [2], { "dtype": "uint8" }),
    "u": new gw.data.Tensor([65535, 1], [2], { "dtype": "uint16" }),
    "w": new gw.data.Tensor([4e9, 2], [2], { "dtype": "uint32" }),
    "e": new gw.data.Tensor([0.5, -448], [2], { "dtype": "fp8_e4m3" }),
    "e5": new gw.data.Tensor([0.25, 57344], [2], { "dtype": "fp8_e5m2" }),
    "k": new gw.data.Tensor([1, 0], [2], { "dtype": "bool" })
});

async function written(tensors, format) {
    const chunks = [];
    const files = new Set();
    await gw.data.writeTensors((chunk, file) => {
        chunks.push(chunk);
        files.add(file);
    }, tensors, { format });
    return { "bytes": new Uint8Array(chunks.flatMap((chunk) => [...chunk])), "files": [...files] };
}

const valuesOf = async (tensors) => Object.fromEntries(await Promise.all(Object.entries(tensors).map(async ([key, each]) => [key, [each.dtype, each.shape, Array.from(await each.data())]])));

test("writeTensors() writes a PyTorch file and a safetensors file that read back as they were", async () => {
    const tensors = TENSORS();
    const expected = await valuesOf(tensors);
    for (const [format, file] of [["pytorch", "tensors.pt"], ["safetensors", "tensors.safetensors"]]) {
        const { bytes, files } = await written(tensors, format);
        assert.deepEqual(files, [file]);
        const read = await gw.data.readTensors(bytes);
        assert.deepEqual(await valuesOf(read.tensors), expected, format);
        Object.values(read.tensors).forEach((each) => each.dispose());
    }
    const again = await written(tensors, "pytorch");
    assert.deepEqual(again.bytes, (await written(tensors, "pytorch")).bytes, "the same tensors, the same bytes");
    Object.values(tensors).forEach((each) => each.dispose());
});

test("writeTensors() refuses what a format cannot hold, and options it does not have", async () => {
    const narrow = { "q": new gw.data.Tensor([1, -2], [2], { "dtype": "int4" }) };
    await assert.rejects(written(narrow, "pytorch"), /tensor "q" is of int4, which a pytorch file has no dtype for/);
    await assert.rejects(written(narrow, "safetensors"), /tensor "q" is of int4, which a safetensors file has no dtype for/);
    await assert.rejects(written({}, "numpy"), /"format" must be "safetensors", "pytorch" or "npz"/);
    await assert.rejects(gw.data.writeTensors(() => {}, { "x": [1] }, { "format": "pytorch" }), /an object of tensors by name/);
    await assert.rejects(gw.data.writeTensors(null, {}, { "format": "pytorch" }), /needs a callback/);
    narrow.q.dispose();
});

test("export({ format: \"pytorch\", weights: \"pt\" }) writes model.pt, which model.py's load() reads with PyTorch alone", async () => {
    const input = new gw.layers.Input({ "shape": [3] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2, "name": "fc" }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    const files = {};
    await model.export((chunk, file) => {
        files[file] = [...files[file] ?? [], ...chunk];
    }, { "format": "pytorch", "weights": "pt" });
    assert.deepEqual(Object.keys(files), ["model.py", "model.pt"]);
    const source = new TextDecoder().decode(Uint8Array.from(files["model.py"]));
    assert.match(source, /def load\(path="model\.pt"\):/);
    assert.match(source, /torch\.load\(path, weights_only=True\)/);
    assert.doesNotMatch(source, /safetensors/);
    const read = await gw.data.readTensors(Uint8Array.from(files["model.pt"]));
    const weights = await model.getWeights();
    assert.deepEqual(Array.from(await read.tensors["fc.kernel"].data()), Array.from(await weights["fc/kernel"].data()));
    [read.tensors, weights].forEach((each) => Object.values(each).forEach((tensor) => tensor.dispose()));
    await assert.rejects(model.export(() => {}, { "format": "pytorch", "weights": "npz" }), /"weights" must be "safetensors" or "pt"/);
    await assert.rejects(model.export(() => {}, { "weights": "pt" }), /"weights" is not an option of format "gradweaver"/);
    await model.dispose();
});
