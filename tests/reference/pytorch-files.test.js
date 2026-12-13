// What PyTorch itself writes with torch.save(), read here with no Python (src/model/torch-file/): a
// state dict of every dtype GradWeaver reads, with views and a Parameter, compared with PyTorch's
// own values; a training checkpoint, whose state dict is found without a `key`; and an nn.Sequential's
// state dict imported with { layout: "pytorch" } into the same model built here, which then predicts
// what PyTorch does. From bytes and from a stream (whose format its first entry's name tells).
// Skipped where no Python has torch (a failure under GRADWEAVER_STRICT, as on CI: strict.js).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch"], "pytorch");
const skip = problem ?? false;
requireOnStrict("a Python with PyTorch is here", problem);

const SCRIPT = `import json, sys, torch
folder = sys.argv[1]
torch.manual_seed(0)
base = torch.randn(4, 6)
sd = {
    "float32": base, "view": base[1:, ::2], "transposed": base.t(), "row": base[2],
    "float64": torch.randn(3, dtype=torch.float64), "float16": torch.randn(3).half(), "bfloat16": torch.randn(3).bfloat16(),
    "int64": torch.tensor([-5, 7, 2**31 - 1]), "int32": torch.tensor([1, -2], dtype=torch.int32), "int16": torch.tensor([3, -4], dtype=torch.int16),
    "int8": torch.tensor([-128, 127], dtype=torch.int8), "uint8": torch.tensor([0, 255], dtype=torch.uint8), "bool": torch.tensor([True, False]),
    "uint16": torch.tensor([65535, 1], dtype=torch.uint16), "uint32": torch.tensor([4000000000, 2], dtype=torch.uint32),
    "fp8_e4m3": torch.tensor([0.5, -448.0]).to(torch.float8_e4m3fn), "fp8_e5m2": torch.tensor([0.25, 57344.0]).to(torch.float8_e5m2),
    "parameter": torch.nn.Parameter(torch.randn(2, 2)),
}
torch.save(sd, folder + "/sd.pt")
values = {key: [list(value.shape), value.detach().double().flatten().tolist() if value.is_floating_point() else value.flatten().tolist()] for key, value in sd.items()}
net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))
optimizer = torch.optim.Adam(net.parameters())
net(torch.randn(5, 4)).sum().backward()
optimizer.step()
torch.save(net.state_dict(), folder + "/net.pt")
torch.save({"epoch": 3, "model": net.state_dict(), "optimizer": optimizer.state_dict()}, folder + "/checkpoint.pt")
x = torch.linspace(-1, 1, 8).reshape(2, 4)
print(json.dumps({"values": values, "x": x.flatten().tolist(), "y": net(x).detach().flatten().tolist()}))
`;

test("what torch.save() writes reads as PyTorch holds it, and a module's weights predict as PyTorch does", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-pt-"));
    try {
        writeFileSync(join(folder, "save.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "save.py"), folder], { "encoding": "utf8", "timeout": 300000 });
        assert.equal(run.status, 0, run.stderr);
        const expected = JSON.parse(run.stdout);
        const sd = new Uint8Array(readFileSync(join(folder, "sd.pt")));
        for (const source of [sd, new ReadableStream({ start(controller) { controller.enqueue(sd); controller.close(); } })]) {
            const { tensors } = await gw.data.readTensors(source);
            assert.deepEqual(Object.keys(tensors).sort(), Object.keys(expected.values).sort());
            for (const [key, [shape, values]] of Object.entries(expected.values)) {
                assert.deepEqual(tensors[key].shape, shape, key);
                assert.deepEqual(Array.from(await tensors[key].data()), values.map((value) => (typeof value === "boolean" ? Number(value) : value)), key);
                tensors[key].dispose();
            }
        }

        const checkpoint = await gw.data.readTensors(new Uint8Array(readFileSync(join(folder, "checkpoint.pt"))));
        assert.deepEqual(Object.keys(checkpoint.tensors).sort(), ["0.bias", "0.weight", "2.bias", "2.weight"], "the model's, not Adam's (whose state is by number)");
        Object.values(checkpoint.tensors).forEach((tensor) => tensor.dispose());

        const input = new gw.layers.Input({ "shape": [4] });
        const hidden = new gw.layers.Dense({ "units": 3, "activation": "relu", "name": "first" }).connect(input);
        const output = new gw.layers.Dense({ "units": 2, "name": "second" }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
        await model.importWeights(new Uint8Array(readFileSync(join(folder, "net.pt"))), { "layout": "pytorch", "names": { "first": "0", "second": "2" } });
        const x = new gw.data.Tensor(expected.x, [2, 4]);
        const y = await model.predict(x);
        assertClose(Array.from(await y.data()), expected.y, 1e-5);
        [x, y].forEach((tensor) => tensor.dispose());
        await model.dispose();
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
