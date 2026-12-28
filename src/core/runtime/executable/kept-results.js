// The results a step on a device with memory of its own keeps there (`keep: true`), as tensors of
// their own: copied at the end of each run out of the plan's memory into buffers of their own, or,
// where the step hands its results over (the executable's `handOver`, which eager ops and
// Computations set), written by its kernels into buffers made for the run, which the tensors take
// as they are. A plan that hands its results over holds none of them between runs, and its runs
// copy nothing. A result whose memory is not the step's own work (an input's, a variable's, a
// constant's), and a second result of the same memory, are still copied.

import { sizeOf } from "../../graph/shape.js";
import { DEVICE } from "../../compiler/placement.js";
import { allocateFor } from "../../tensor/device.js";

/**
 * The values whose buffers each run makes and hands over: for each kept result, in the order of
 * the fetches, the memory it is (`rootOf`: a view shares its input's), where a unit on the device
 * computes it, the first time that memory is fetched. Not memory assigned to a variable, which the
 * variable takes. Returns a Set of the values, for the plan's buffer pool to leave alone
 * (memory.js BufferPool).
 */
export function handedOver(program, kept, rootOf, origin, assigned) {
    const handed = new Set();
    for (const index of program.fetches) {
        const root = rootOf(index);
        if (kept.has(index) && origin[root] === DEVICE && !assigned.has(root)) {
            handed.add(root);
        }
    }
    return handed;
}

/**
 * Makes the buffers of a run's handed values (plan.handed) and gives them to their records, where
 * the kernels write them. Returns them, for the run to free should it fail before its results
 * take them.
 */
export function makeHanded(plan, values, device) {
    const made = [];
    try {
        for (const index of plan.handed) {
            const buffer = allocateFor(device, values[index].dtype, sizeOf(plan.host[index].shape));
            made.push(buffer);
            plan.device[index].data = buffer;
        }
    } catch (error) {
        made.forEach((buffer) => device.free(buffer));
        throw error;
    }
    return made;
}

/**
 * The buffers of the results that stay on the device (plan.kept), one per fetch, null for a result
 * on the host. A result whose memory the run made for it (plan.handed) takes that buffer, the first
 * of the results that are that memory; any other is copied into a buffer of its own after the
 * plan's last work (from the buffer it was copied aside to before the assignments, if it was:
 * plan.aside), and the copies are sent: waited for unless `handOver`, whose runs do not wait for
 * the device's check of their work (device-run.js). Frees the copies again if they fail.
 */
export async function keepResults(plan, program, device, handOver = false) {
    const { values, fetches } = program;
    const buffers = [];
    // The roots whose handed buffer a result took, and the buffers allocated here.
    const taken = new Set();
    const copies = [];
    try {
        for (const index of fetches) {
            const root = plan.rootOf(index);
            if (!plan.kept.has(index)) {
                buffers.push(null);
            } else if (plan.handed.has(root) && !taken.has(root)) {
                taken.add(root);
                buffers.push(plan.device[root].data);
            } else {
                const { dtype } = values[index];
                const count = sizeOf(plan.host[index].shape);
                const buffer = allocateFor(device, dtype, count);
                copies.push(buffer);
                buffers.push(buffer);
                if (count > 0) {
                    device.copy(plan.aside.get(index) ?? plan.device[index].data, buffer, device.byteLength(dtype, count));
                }
            }
        }
        if (copies.length > 0) {
            await device.submit(!handOver);
        }
    } catch (error) {
        copies.forEach((buffer) => device.free(buffer));
        throw error;
    }
    return buffers;
}
