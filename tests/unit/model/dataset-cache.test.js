// The dataset's cache on the host (cacheMemory): sizes as numbers and strings, budgets for the
// host and the GPU, and samples counted by the bytes they really take. The GPU's part is in
// tests/cases/webgpu/tensor-datasets.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { BATCHES } from "../../../src/data/dataset.js";
import { bytesOf } from "../../../src/data/memory-size.js";

const { Dataset, Tensor } = gw.data;

test("a memory size is a number of bytes, or a string of one and a unit, in 1024s", () => {
    const sizes = [
        [33554432, 33554432], [1.9, 1], [0, 0], ["33554432", 33554432], ["0", 0], ["512", 512], ["512B", 512],
        ["32MB", 32 * 2 ** 20], ["32 MiB", 32 * 2 ** 20], ["32mb", 32 * 2 ** 20], ["32M", 32 * 2 ** 20],
        ["512k", 512 * 1024], ["1KiB", 1024], ["1.5GB", 1.5 * 2 ** 30], [" 2 GiB ", 2 * 2 ** 30], ["1TB", 2 ** 40], [".5K", 512]
    ];
    for (const [size, bytes] of sizes) {
        assert.equal(bytesOf(size, "size"), bytes, JSON.stringify(size));
    }
    for (const size of [-1, NaN, Infinity, "", "MB", "32 apples", "-5MB", "1e3", "5 iB", "32MBs", null, [32], {}]) {
        assert.throws(() => bytesOf(size, "Some size"), (error) => error instanceof TypeError && /Some size is a number of bytes/.test(error.message), JSON.stringify(size));
    }
});

// A loader of samples of `values` values each, which counts its calls.
function counted(values, dtype = "float32") {
    const calls = { "count": 0 };
    const loader = async (k) => {
        calls.count++;
        return { "x": new Tensor(Array.from({ "length": values }, (_, i) => (k + i) % 4), [values], { dtype }), "y": new Tensor([k % 2], [1]) };
    };
    return { calls, loader };
}

// Loads every batch of a dataset `epochs` times, as a model's passes do on the host.
async function passes(dataset, epochs) {
    for (let epoch = 0; epoch < epochs; epoch++) {
        for await (const batch of dataset[BATCHES](epoch)) {
            batch.dispose();
        }
    }
}

test("cacheMemory takes a size, or { host, gpu, remote }, as numbers or strings; and refuses others", () => {
    const { loader } = counted(2);
    for (const cacheMemory of [0, 1024, "1MB", { "host": "1MB" }, { "gpu": 2048 }, { "host": 0, "gpu": "1GB" }, { "remote": "2GB" }, {}]) {
        new Dataset(loader, { cacheMemory }).dispose();
    }
    for (const [cacheMemory, message] of [["5 apples", /"cacheMemory" is a number of bytes/], [-1, /"cacheMemory" is a number of bytes/], [{ "cpu": 5 }, /"cacheMemory": there is no option "cpu"\. The options: host, gpu, remote\./], [[5], /"cacheMemory" is a number of bytes/], [{ "gpu": "lots" }, /"cacheMemory"'s "gpu" is a number of bytes/]]) {
        assert.throws(() => new Dataset(loader, { cacheMemory }), message, JSON.stringify(cacheMemory));
    }
});

test("the host's cache counts what a sample's tensors take: 4 bytes a float32, half a byte an fp4", async () => {
    // 3 float32 values and 1: 16 bytes a sample. A budget of 40 keeps 2 of 4.
    const plain = counted(3);
    const kept = new Dataset(plain.loader, { "batch": 2, "cacheMemory": "40B" });
    kept.add(0, 1, 2, 3);
    await passes(kept, 2);
    assert.equal(plain.calls.count, 4 + 2, "two kept, two loaded again");
    // 8 fp4 values (4 bytes) and a float32 (4 bytes): 8 bytes a sample. 40 bytes keep all 4.
    const narrow = counted(8, "fp4_e2m1");
    const all = new Dataset(narrow.loader, { "batch": 2, "cacheMemory": { "host": 40 } });
    all.add(0, 1, 2, 3);
    await passes(all, 3);
    assert.equal(narrow.calls.count, 4, "every sample kept, counted packed");
    // A "gpu" budget keeps nothing on the host, and nothing goes to a GPU without a model there.
    const gpuOnly = counted(3);
    const none = new Dataset(gpuOnly.loader, { "batch": 2, "cacheMemory": { "gpu": "1MB" } });
    none.add(0, 1, 2, 3);
    await passes(none, 2);
    assert.equal(gpuOnly.calls.count, 8, "loaded every time");
    [kept, all, none].forEach((dataset) => dataset.dispose());
});
