// Bugs fixed in gw.model.import() and importWeights() of other tools' files, each with its test.

import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { residualFile } from "../../helpers/onnx-models.js";

test("an ONNX file in a Node Buffer at an odd offset of a larger buffer (a small file's) imports", async () => {
    const bytes = await residualFile();
    const larger = new Uint8Array(bytes.length + 5);
    larger.set(bytes, 1);
    // A Buffer's slice() is a view, so the tensors' bytes must be copied before they are read as floats.
    const model = await gw.model.import(Buffer.from(larger.buffer, 1, bytes.length));
    const x = new gw.data.Tensor(new Float32Array(192), [1, 3, 8, 8]);
    const scores = await model.predict(x);
    assert.equal((await scores.data()).length, 2);
    [x, scores].forEach((tensor) => tensor.dispose());
    await model.dispose();
});
