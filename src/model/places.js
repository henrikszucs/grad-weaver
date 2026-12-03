// Where the tensors a model runs on are (see docs/plans/done/2026-12-03-tensors-on-resources.md): a
// step on a GPU resource takes those on that resource as they are, and the others from the host;
// a tensor on another resource is read back first. Done before the step starts, in the order of
// the model's calls (and of a pass's batches), so that a step never waits inside its turn of a
// device for another one.

import { deviceOf } from "../core/tensor/device.js";
import { PLACE, Tensor } from "../core/tensor/index.js";

// True if `tensor` is a live tensor on the device `device`.
function isOn(tensor, device) {
    return tensor instanceof Tensor && !tensor.disposed && tensor[PLACE]?.device === device;
}

/**
 * The tensors (an array; anything else is left for the step to refuse) as a step on `replica`
 * takes them: { tensors, keep, dispose() }. `keep` is true where every one is on the replica's
 * GPU, whose results then stay there too; dispose() frees the copies read back.
 */
export async function placeTensors(tensors, replica) {
    const { device } = replica;
    const local = device.hostMemory === false;
    const made = [];
    const placed = [];
    try {
        for (const tensor of tensors) {
            if (!(tensor instanceof Tensor) || tensor.disposed || tensor.resource === "host" || (local && isOn(tensor, device))) {
                placed.push(tensor);
            } else {
                const copy = await tensor.to("host");
                made.push(copy);
                placed.push(copy);
            }
        }
    } catch (error) {
        made.forEach((tensor) => tensor.dispose());
        throw error;
    }
    return {
        "tensors": placed,
        "keep": local && tensors.length > 0 && tensors.every((tensor) => isOn(tensor, device)),
        "dispose": () => made.forEach((tensor) => tensor.dispose())
    };
}

/**
 * A batch of a pass ({ x, y, size, dispose() }) as its steps take it: its tensors on `device`
 * (the GPU of a model on one resource, or null) stay there, the others go to the host, read back
 * from another resource, whose copies are freed at once. Changes the batch's tensors in place,
 * so that its dispose() frees what it holds; frees the batch if a read fails.
 */
export async function placeBatch(batch, device) {
    try {
        for (const tensors of [batch.x, batch.y]) {
            for (let position = 0; position < tensors.length; position++) {
                const tensor = tensors[position];
                if (tensor.resource !== "host" && !(device !== null && isOn(tensor, device))) {
                    tensors[position] = await tensor.to("host");
                    tensor.dispose();
                }
            }
        }
        return batch;
    } catch (error) {
        batch.dispose();
        throw error;
    }
}

/**
 * The GPU a dataset keeps samples on first for a pass of a model on one resource, `replica`
 * (data/cache.js): { resource, device } where that resource is a GPU here; else, and for a model
 * on several resources (replica null), whose batches are split on the host, null.
 */
export function cacheTarget(replica) {
    if (replica === null || !replica.onDevice) {
        return null;
    }
    let device;
    try {
        device = deviceOf(replica.resource);
    } catch {
        // A resource of another instance ("remote") holds no tensors here.
        return null;
    }
    return device === null ? null : { "resource": replica.resource, device };
}
