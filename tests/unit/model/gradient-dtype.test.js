// Smaller gradients (distribution { mode: "replicas", gradientDType }, step 17 of the distribution
// plan, src/model/build/split.js): each replica rounds its gradients to the dtype before they
// travel, adding what rounding left before (error feedback), so another instance sends half or a
// quarter of the gradient bytes; the training stays close to that in float32; each replica keeps
// its residuals, which are not weights; and a checkpoint resumes without the option.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { linkedChannels } from "../../helpers/links.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const L = gw.layers;

async function offered() {
    const { ends, counted } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    const local = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [local] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": local } });
    return { remote, counted, "remove": async () => {
        await gw.backend.removeResource(remote);
        await gw.backend.removeResource(local);
    } };
}

function model(resources, gradientDType) {
    const input = new L.Input({ "shape": [8] });
    const hidden = new L.Dense({ "name": "hidden", "units": 256, "activation": "tanh", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 1 }) }).connect(input);
    return gw.model.create({
        "inputs": [input], "outputs": [new L.Dense({ "name": "out", "units": 2, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 2 }) }).connect(hidden)],
        "losses": [new gw.losses.MeanSquaredError({ "name": "loss" })], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), resources,
        "distribution": { "mode": "replicas", "shares": "equal", ...(gradientDType ? { gradientDType } : {}) }
    });
}

test("gradients travel in half or a quarter of the bytes, and the training stays close to float32's", async () => {
    const results = {};
    for (const gradientDType of [null, "float16", "fp8_e4m3"]) {
        const other = await offered();
        const local = await gw.backend.addResource({ "backend": CPU.name });
        const trained = await model([local, other.remote], gradientDType);
        const data = arrayDataset(waveSamples(64), { "batch": 16 });
        await trained.fit(data, { "epochs": 1 });
        const before = other.counted[1].bytes;
        await trained.fit(data, { "epochs": 4 });
        results[gradientDType ?? "float32"] = { "bytes": other.counted[1].bytes - before, "loss": (await trained.evaluate(data)).losses[0] };
        if (gradientDType === "float16") {
            const weights = await trained.getWeights();
            assert.ok(Object.keys(weights).every((name) => !name.includes("residual")), "residuals are not weights");
            Object.values(weights).forEach((tensor) => tensor.dispose());
            // A checkpoint resumes on a model without the option.
            const checkpoint = await exportBytes(trained, { "optimizer": true });
            const resumed = await gw.model.import(checkpoint, { "resources": [local] });
            await resumed.fit(data, { "epochs": 1 });
            await resumed.dispose();
        }
        await trained.dispose();
        await other.remove();
        await gw.backend.removeResource(local);
    }
    const { float32, float16, fp8_e4m3: fp8 } = results;
    assert.ok(float16.bytes < 0.6 * float32.bytes, `float16: ${float16.bytes} bytes from the other instance, float32 ${float32.bytes}`);
    assert.ok(fp8.bytes < 0.35 * float32.bytes, `fp8: ${fp8.bytes} bytes, float32 ${float32.bytes}`);
    for (const [name, { loss }] of Object.entries({ float16, fp8 })) {
        assert.ok(Math.abs(loss - float32.loss) < 0.1 * float32.loss + 1e-3, `${name}: loss ${loss}, float32 ${float32.loss}`);
    }
});

test("gradientDType is a narrow float of replicas", async () => {
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    await assert.rejects(model(ids, "int8"), /"distribution.gradientDType" must be "float16", "bfloat16", "fp8_e4m3", "fp8_e5m2"/);
    await assert.rejects(gw.model.create({ "inputs": [], "outputs": [], "resources": ids, "distribution": { "mode": "sections", "gradientDType": "float16" } }), /no option "gradientDType"|"gradientDType"/);
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});
