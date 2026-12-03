// Where the tensors a model runs on are (see docs/plans/2026-12-03-tensors-on-resources.md): a
// step on a GPU resource takes those on that resource as they are, and the others from the host;
// a tensor on another resource is read back first. Done before the step starts, in the order of
// the model's calls, so that a step never waits inside its turn of a device for another one.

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
