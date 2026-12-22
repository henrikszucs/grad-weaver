// GPU cases: models on several resources, one of them the GPU or all of them on it (the option
// `distribution`): sections on a GPU and the CPU, a model larger than the `memory` of each GPU
// resource, replicas that share each batch (with a normalization too, by their speed), and the
// limit of a resource's memory itself.

import gw from "../../../src/index.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";
import { agree, caseList, check, gpuBackend, rejects, same } from "./checks.js";

export const { cases, add } = caseList();

const samples = waveSamples(40);
const data = (batch = 16) => arrayDataset(samples, { batch });

// A chain of equal layers with a normalization, whose variables a training step assigns.
async function chain(resources, distribution, units = 32) {
    const dense = (name, size, seed, activation) => new gw.layers.Dense({ name, "units": size, activation, "kernelInitializer": new gw.initializers.HeNormal({ seed }) });
    const input = new gw.layers.Input({ "name": "in", "shape": [8] });
    let value = new gw.layers.BatchNormalization({ "name": "normed" }).connect(dense("layer0", units, 1, "relu").connect(input));
    for (let index = 1; index <= 4; index++) {
        value = dense(`layer${index}`, units, index + 1, "tanh").connect(value);
    }
    return gw.model.create({
        "inputs": [input], "outputs": [dense("scores", 2, 9).connect(value)], resources, distribution,
        "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.005 })
    });
}

// What a model gives after two epochs, its model disposed.
async function resultsOf(model, options = {}) {
    const history = await model.fit(data(), { "epochs": 2, ...options });
    const evaluation = await model.evaluate(data());
    const probe = new gw.data.Tensor(samples.slice(0, 3).flatMap(({ x }) => x), [3, 8]);
    const predicted = await model.predict(probe);
    const predictions = [...await predicted.data()];
    probe.dispose();
    predicted.dispose();
    await model.dispose();
    return { "losses": history.flatMap(({ losses }) => losses.train), "evaluated": [...evaluation.losses, ...evaluation.metrics], predictions };
}

function agreeAll(actual, expected, what) {
    for (const part of ["losses", "evaluated", "predictions"]) {
        agree(actual[part], expected[part], "float64", 1e-3, `${part} ${what}`);
    }
}

async function withResources(options, run) {
    const ids = [];
    try {
        for (const each of options) {
            ids.push(await gw.backend.addResource(each));
        }
        await run(...ids);
    } finally {
        for (const id of ids) {
            await gw.backend.removeResource(id);
        }
    }
}

add("in sections on the GPU and the CPU, a model trains as on the CPU", () => withResources([{ "backend": "js" }, { "backend": gpuBackend.name }], async (cpu, gpu) => {
    const expected = await resultsOf(await chain([cpu]));
    const { tensors } = gw.memory();
    // The GPU in the middle, and first and last: what its forward pass leaves for its backward
    // pass stays on it while the CPU computes.
    const outer = { "layer0": gpu, "normed": gpu, "layer1": cpu, "layer2": cpu, "layer3": cpu, "layer4": gpu, "scores": gpu };
    const inner = Object.fromEntries(Object.entries(outer).map(([layer, resource]) => [layer, resource === gpu ? cpu : gpu]));
    for (const [what, layers] of Object.entries({ outer, inner })) {
        const model = await chain([cpu, gpu], { "mode": "sections", layers });
        same(model.distribution().resources.length, 2, "both hold a section");
        agreeAll(await resultsOf(model), expected, `with the GPU's layers ${what}`);
    }
    same(gw.memory().tensors, tensors, "nothing stays behind");
}));

add("a model larger than the memory of each GPU resource trains in sections, within their limits", () => withResources([{ "backend": gpuBackend.name }], async (free) => {
    const sections = { "mode": "sections", "batch": 16 };
    const alone = await chain([free], sections, 128);
    const [{ memory }] = alone.distribution().resources;
    const expected = await resultsOf(alone);
    const limit = Math.ceil(memory * 0.6);
    const small = { "backend": gpuBackend.name, "memory": limit };
    await withResources([small, small, small], async (...ids) => {
        await rejects(chain([ids[0]], sections, 128), (error) => /does not fit/.test(error.message), "one of them cannot hold it");
        const model = await chain(ids, sections, 128);
        check(model.distribution().resources.length >= 2, "several hold it");
        let most = 0;
        const onBatchEnd = () => {
            const { bytes } = gw.memory();
            most = Math.max(most, ...ids.map((id) => bytes[id] ?? 0));
        };
        agreeAll(await resultsOf(model, { "callbacks": { onBatchEnd } }), expected, "in sections");
        check(most > 0 && most <= limit, `${most} of ${limit} bytes`);
    });
}));

add("replicas on the GPU and the CPU share each batch and train as one resource", () => withResources([{ "backend": "js" }, { "backend": gpuBackend.name }], async (cpu, gpu) => {
    // Without the normalization's own statistics, which each share of a batch has of its own.
    const make = (resources, distribution) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const dense = (units, seed, activation) => new gw.layers.Dense({ units, activation, "kernelInitializer": new gw.initializers.HeNormal({ seed }) });
        return gw.model.create({
            "inputs": [input], "outputs": [dense(2, 2).connect(dense(16, 1, "relu").connect(input))], resources, distribution,
            "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
        });
    };
    const expected = await resultsOf(await make([cpu]));
    for (const resources of [[gpu, cpu], [cpu, gpu]]) {
        for (const shares of [[3, 1], [0, 1], "speed"]) {
            const model = await make(resources, { "mode": "replicas", shares });
            agreeAll(await resultsOf(model), expected, `with the shares ${shares}, ${resources[0]} first`);
        }
    }
}));

add("replicas with a normalization whose shares follow their speed train the same in every run on the GPU and the CPU, as equal shares", () => withResources([{ "backend": "js" }, { "backend": "js" }, { "backend": gpuBackend.name }], async (cpu, other, gpu) => {
    // Each share normalizes by its own statistics, so shares by speed cut a batch into the groups of
    // equal shares, of which a resource computes whole ones, whatever was measured (step 19 of the
    // distribution plan): before, the second division measured gave 12 samples of 16 to whichever
    // resource had been faster, and the losses followed it.
    const expected = await resultsOf(await chain([cpu, other], { "mode": "replicas", "shares": "equal" }));
    for (const resources of [[gpu, cpu], [cpu, gpu]]) {
        for (const run of [1, 2]) {
            agreeAll(await resultsOf(await chain(resources, { "mode": "replicas", "syncEvery": 1 })), expected, `run ${run}, ${resources[0]} first`);
        }
    }
}));

add("a GPU resource's memory limit holds, and plans of other batch sizes make room", () => withResources([{ "backend": gpuBackend.name }], async (free) => {
    const sizes = [40, 20, 10, 8, 5, 4];
    const losses = async (model) => {
        const found = [];
        for (const size of sizes) {
            found.push(...(await model.evaluate(data(size))).losses);
        }
        await model.dispose();
        return found;
    };
    const first = await chain([free], undefined, 64);
    await first.evaluate(data(sizes[0]));
    const room = Math.ceil(gw.memory().bytes[free] * 1.05);
    const expected = await losses(first);
    await withResources([{ "backend": gpuBackend.name, "memory": room }, { "backend": gpuBackend.name, "memory": 2048 }], async (limited, tiny) => {
        agree(await losses(await chain([limited], undefined, 64)), expected, "float64", 1e-5, "losses at each batch size");
        check((gw.memory().bytes[limited] ?? 0) <= room, "within the limit");
        let failure = null;
        const model = await chain([tiny], undefined, 64).catch((error) => {
            failure = error;
            return null;
        });
        await model?.evaluate(data()).catch((error) => {
            failure = error;
        });
        await model?.dispose();
        check(failure?.name === "OutOfMemoryError" && failure.resource === tiny, `an OutOfMemoryError, not ${failure}`);
    });
}));
