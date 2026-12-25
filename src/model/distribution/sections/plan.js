// Deciding the sections of a model and making them: the costs of its layers (costs.js) and the
// speeds and limits of its resources (measure.js) go to the partitioner (partition.js); the model is
// cut where it says (cut.js), and each section compiled on its resource. Their plans then say what
// they really need: where that is more than a resource may use, the estimate is corrected and the
// model divided again.

import { getResource, memoryOf } from "../../../backend/registry.js";
import { getDType } from "../../../core/dtype/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { bytesIn } from "../../../core/memory.js";
import { GradWeaverError } from "../../../errors.js";
import { stepsOf } from "../../compile.js";
import { STEPS } from "../../replica.js";
import { replicaOn } from "../../replicas.js";
import { measureResource } from "../measure.js";
import { costsOf } from "./costs.js";
import { cutModel } from "./cut.js";
import { chooseParts, partitionInParts } from "./parts.js";
import { partition } from "./partition.js";
import { bytesOfValue, layersOf } from "./place.js";

// How often the estimate of the memory is corrected before the model counts as too large.
const ATTEMPTS = 10;

// The bytes of a variable on a device, as it is kept between steps: none of the device's where it
// cannot hold the dtype (a metric's float64 counts, on a GPU), which then stays on the host.
function bytesOn(device, { masterDType, shape }) {
    if (!device.byteLength) {
        return sizeOf(shape) * getDType(masterDType).array.BYTES_PER_ELEMENT;
    }
    return device.canStore(masterDType) ? device.byteLength(masterDType, sizeOf(shape)) : 0;
}

const inMegabytes = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MB`;

// The model's parts where every layer has a resource given: [{ resource, layers }], where a
// resource may have layers that do not follow each other.
function givenParts(names, layers, resources) {
    return resources.map((id, resource) => ({ resource, "layers": names.filter((name) => layers[name] === id) })).filter((part) => part.layers.length > 0)
        .sort((a, b) => names.indexOf(a.layers[0]) - names.indexOf(b.layers[0]));
}

// A section's bytes: its variables, and the plans of the step that needs most, with the values that
// wait between its stages.
function memoryIn(replica, section, cut, variables, batch) {
    const perStep = Object.values(cut.steps).map(({ levels }) => {
        const own = levels.flat().filter((stage) => stage.section === section);
        const kept = new Set(own.flatMap((stage) => stage.takes));
        const { inputs } = cut.sections[section].graph;
        const waiting = [...kept].map((value) => bytesOfValue(inputs.get(value), batch));
        return [...waiting, ...own.map((stage) => replica.plan(stage.name, batch).peakMemory)].reduce((sum, bytes) => sum + bytes, 0);
    });
    return variables + Math.max(...perStep);
}

/**
 * Divides a model among `resources` and compiles its sections.
 * - layers: layer name -> the resource it must be on; the others go where they are best
 * - batch:  the batch size its memory is planned for
 * Resolves to { replicas, cut, parts, sections }: the sections' replicas in the order of the model's
 * layers, what cutModel() made, the parts a batch is cut into (`microbatches`, chosen for "auto"),
 * and per section { layers, memory } (the names, and the planned bytes).
 */
export async function makeSections(built, resources, compile, { layers: given, batch, microbatches = 1 }) {
    const names = layersOf(built);
    const unknown = Object.keys(given).filter((name) => !names.includes(name));
    if (unknown.length > 0) {
        throw new RangeError(`"distribution.layers" names ${unknown.map((name) => `"${name}"`).join(", ")}, but the model's layers that calculate are: ${names.join(", ")}.`);
    }
    // With microbatches, the training step is split in two (microbatches.js).
    const steps = stepsOf(built, built.split || built.phases?.[0].split ? STEPS.primary : STEPS.single);
    const { layers, crossing } = costsOf(built.graph, steps.train ?? steps["train:0"] ?? steps.gradients ?? steps["gradients:0"] ?? steps.predict, names, batch);
    const devices = resources.map((id) => getResource(id).device);
    const limits = resources.map((id, index) => (memoryOf(id, devices[index]) ?? Infinity) - bytesIn(id));
    const variables = devices.map((device) => layers.map((layer) => layer.variables.reduce((sum, variable) => sum + bytesOn(device, variable), 0)));
    const placed = names.every((name) => Object.hasOwn(given, name));
    const speeds = placed && microbatches !== "auto" ? [] : await Promise.all(resources.map((id, index) => measureResource(id, devices[index])));
    // What the working memory of each resource is of its estimate, and whether a plan has said so.
    let factors = resources.map(() => 1);
    let measured = false;
    for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
        // With "auto", where the model is cut is chosen with the parts of a batch (parts.js).
        const costs = layers.map((layer, index) => ({
            "work": layer.work,
            "bytes": resources.map((_, resource) => variables[resource][index] + factors[resource] * layer.held),
            "largest": resources.map((_, resource) => factors[resource] * layer.largest),
            "crossing": crossing[index],
            "on": Object.hasOwn(given, layer.name) ? resources.indexOf(given[layer.name]) : null
        }));
        const limited = resources.map((_, index) => ({ ...speeds[index], "limit": limits[index] }));
        const joint = !placed && microbatches === "auto" ? partitionInParts(costs, limited, batch) : null;
        const found = placed ? givenParts(names, given, resources) : (microbatches === "auto" ? joint?.parts : partition(costs, limited))
            ?.map(({ resource, from, to }) => ({ resource, "layers": names.slice(from, to) }));
        if (!found && !measured) {
            // Only the estimate says that it does not fit: divided by the variables alone, the
            // plans of the sections say what they need.
            factors = resources.map(() => 0);
            measured = true;
            continue;
        }
        if (!found) {
            break;
        }
        const sectionOf = new Map(found.flatMap((part, section) => part.layers.map((name) => [name, section])));
        const cut = cutModel(built.graph, steps, sectionOf, found.length);
        const replicas = [];
        try {
            for (const [section, { resource }] of found.entries()) {
                const own = cut.sections[section];
                replicas.push(replicaOn({ "graph": own.graph, "steps": own.steps, "inputNames": built.inputNames, batch }, resources[resource], compile, Object.keys(own.steps), own.variables));
            }
            await Promise.all(replicas.map((replica) => replica.ready?.()));
            const needs = found.map(({ resource }, section) => {
                const held = cut.sections[section].variables.reduce((sum, name) => sum + bytesOn(devices[resource], built.graph.getVariable(name)), 0);
                return { held, "all": memoryIn(replicas[section], section, cut, held, batch) };
            });
            const over = found.filter(({ resource }, section) => needs[section].all > limits[resource]);
            if (over.length > 0 && placed) {
                // Every layer was placed by hand: no other division to try.
                const short = over.map((part) => `the section on "${resources[part.resource]}" needs ${inMegabytes(needs[found.indexOf(part)].all)} of its ${inMegabytes(limits[part.resource])}`);
                throw new GradWeaverError(`The model does not fit on its resources in the sections that "distribution.layers" gives: ${short.join(", ")}. Place the layers otherwise, raise a resource's "memory", or train with a smaller batch ("distribution.batch").`);
            }
            if (over.length === 0) {
                // With "auto", the parts a batch is cut into: each section's work over its speed, what
                // comes to it over its link, and a round trip per part (parts.js).
                const stages = () => found.map(({ resource, "layers": own }, section) => {
                    const work = layers.filter((layer) => own.includes(layer.name)).reduce((sum, layer) => sum + layer.work, 0);
                    const coming = section === 0 ? 0 : crossing[names.indexOf(found[section - 1].layers.at(-1))] ?? 0;
                    const { speed, bandwidth, latency } = speeds[resource];
                    return { "seconds": work / speed + coming / bandwidth, "overhead": 2 * latency };
                });
                const parts = joint?.microbatches ?? (microbatches === "auto" ? chooseParts(stages(), batch) : microbatches);
                return { replicas, cut, parts, "sections": found.map((part, section) => ({ "layers": part.layers, "memory": needs[section].all })) };
            }
            measured = true;
            found.forEach(({ resource, "layers": own }, section) => {
                const part = layers.filter((layer) => own.includes(layer.name));
                const estimate = part.reduce((sum, layer) => sum + layer.held, 0) + Math.max(...part.map((layer) => layer.largest));
                if (needs[section].all > limits[resource]) {
                    factors[resource] = Math.max(1.05 * factors[resource], (needs[section].all - needs[section].held) / estimate);
                }
            });
        } catch (error) {
            replicas.forEach((replica) => replica.dispose());
            throw error;
        }
        replicas.forEach((replica) => replica.dispose());
    }
    const whole = variables[0].reduce((sum, bytes) => sum + bytes, 0);
    const working = Math.max(...factors) * layers.reduce((sum, layer) => sum + layer.held, 0);
    throw new GradWeaverError(`The model does not fit on its resources in sections: its variables take ${inMegabytes(whole)}, and a batch of ${batch} about ${inMegabytes(working)} more, but there is room for ${resources.map((id, index) => `${inMegabytes(limits[index])} on "${id}"`).join(", ")}. Each resource takes whole layers. Add a resource, raise its "memory", or train with a smaller batch ("distribution.batch").`);
}
