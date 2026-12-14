// distribution: "auto" (step 16 of the distribution plan): model.create() estimates a training step
// on one resource, as replicas and in sections, from the work of the model's layers (sections/
// costs.js, at batch 32) and what each resource measures (measure.js: its speed, and its link), and
// takes the fastest that fits in memory. One resource: the fastest that has room, its work over its
// speed. Replicas: the work over their speeds added up (shares by speed: of those whose steps hold
// this thread, a CPU of this process, only the fastest counts, as they compute one after another),
// the fastest the primary, plus the exchange of the weights with the one of the slowest link.
// Sections: only where no resource has room for the whole model, the partitioner then dividing it,
// and choosing the parts a batch is cut into where the resources have room to spare: twice the
// model's estimate over all of them, since parts split the training step, whose gradients are kept
// beside the weights (sections chosen for want of room may have none to spare).
// model.distribution() gives the estimates.

import { getResource, memoryOf } from "../../backend/registry.js";
import { sizeOf } from "../../core/graph/shape.js";
import { bytesIn } from "../../core/memory.js";
import { stepsOf } from "../compile.js";
import { STEPS } from "../replica.js";
import { measureResource } from "./measure.js";
import { costsOf } from "./sections/costs.js";
import { layersOf } from "./sections/place.js";

const BATCH = 32;

/**
 * The distribution of a model (`built`, without the split training step) on `resources`:
 * { resources, distribution, estimates }: the resources it then runs on (the fastest first), the
 * checked option of the mode chosen ({ mode: "single" } for one resource), and the seconds of a
 * step that each mode was estimated at (Infinity where it does not fit or cannot be).
 */
export async function chooseDistribution(built, resources) {
    const steps = stepsOf(built, STEPS.single);
    const { layers } = costsOf(built.graph, steps.train ?? steps["train:0"] ?? steps.predict, layersOf(built), BATCH);
    const work = layers.reduce((sum, layer) => sum + layer.work, 0);
    const devices = resources.map((id) => getResource(id).device);
    const measured = await Promise.all(resources.map((id, index) => measureResource(id, devices[index])));
    // The weights in float32; to train, Adam's two moments and the gradients as large again, and
    // the update's temporaries in its plans; and twice what the layers keep for the backward pass.
    // Measured against the plans: a network of four 256-unit layers, 0.8 MB of weights, takes 5.4 MB.
    const weights = [...built.graph.variables.values()].reduce((sum, variable) => sum + 4 * sizeOf(variable.shape), 0);
    const memory = 6 * weights + 2 * layers.reduce((sum, layer) => sum + layer.held, 0);
    const fits = resources.map((id, index) => memory <= (memoryOf(id, devices[index]) ?? Infinity) - bytesIn(id));
    const seconds = measured.map(({ speed, latency }) => work / speed + 2 * latency);
    const order = resources.map((_, index) => index).filter((index) => fits[index]).sort((a, b) => seconds[a] - seconds[b]);
    const single = order.length === 0 ? Infinity : seconds[order[0]];
    const exchange = (index) => 2 * (weights / measured[index].bandwidth + 2 * measured[index].latency);
    const holds = (index) => devices[index].hostMemory !== false && devices[index].asynchronous !== true;
    const together = order.filter((index) => !holds(index)).reduce((sum, index) => sum + measured[index].speed, 0) + Math.max(0, ...order.filter(holds).map((index) => measured[index].speed));
    const replicas = order.length < 2 ? Infinity : work / together + Math.max(...order.slice(1).map(exchange));
    const sections = resources.length > 1 && order.length === 0 ? work / Math.min(...measured.map(({ speed }) => speed)) : Infinity;
    const estimates = { single, replicas, sections };
    if (single === Infinity && replicas === Infinity && sections === Infinity) {
        throw new RangeError(`distribution "auto": the model needs about ${Math.round(memory / 2 ** 20)} MB to train, which none of its resources has, and sections need two or more.`);
    }
    if (sections < Math.min(single, replicas)) {
        // The sections then choose their parts too (sections/parts.js), where there is room.
        const room = resources.reduce((sum, id, index) => sum + (memoryOf(id, devices[index]) ?? Infinity) - bytesIn(id), 0);
        const microbatches = room >= 2 * memory ? "auto" : 1;
        return { resources, "distribution": { "mode": "sections", "layers": {}, "batch": BATCH, microbatches, estimates }, estimates };
    }
    if (replicas < single) {
        return { "resources": order.map((index) => resources[index]), "distribution": { "mode": "replicas", "shares": "speed", "onLost": "continue", "syncEvery": 1, estimates }, estimates };
    }
    return { "resources": [resources[order[0]]], "distribution": { "mode": "single", estimates }, estimates };
}
