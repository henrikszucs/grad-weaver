// Tensors on a resource: where a resource id keeps tensors, and the work that moves their values
// between the host and a GPU resource's memory. A tensor there holds a buffer of the resource's
// device, in the layout the device keeps its dtype in. Each piece of work runs in a turn of the
// device (../runtime/turns.js), so that it neither falls between a step's phases nor takes the
// reads of a step, and is sent at once, so that its errors are its own. See
// docs/plans/done/2026-12-03-tensors-on-resources.md.

import { getResource } from "../../backend/resources.js";
import { getDType } from "../dtype/index.js";
import { inTurn } from "../runtime/turns.js";

/**
 * The device that holds the tensors of a resource: null for "host" and the CPU resources, whose
 * memory is the host's; a GPU's device. Throws for a resource of another instance ("remote"),
 * which holds none, and an unknown one.
 */
export function deviceOf(resource) {
    if (resource === "host") {
        return null;
    }
    if (typeof resource !== "string") {
        throw new TypeError(`A tensor's resource is "host" or the id of a resource, not ${String(resource)}.`);
    }
    const { backend, device } = getResource(resource);
    if (backend === "remote") {
        throw new TypeError(`Resource "${resource}" is another instance's: it holds no tensors here. Models on it are given tensors on the host.`);
    }
    return device.hostMemory === false ? device : null;
}

// Throws unless `device` (of `resource`) can hold `dtype`.
export function requireStorable(device, resource, dtype) {
    if (!device.canStore(dtype)) {
        throw new TypeError(`Resource "${resource}" cannot hold ${dtype}; keep the tensor on the host.`);
    }
}

// A buffer for `count` values of `dtype` on the device: at least one value's, so that an empty
// tensor has one too.
export function allocateFor(device, dtype, count) {
    return device.allocate(device.byteLength(dtype, Math.max(count, 1)));
}

// Resolves to the values of a tensor on a device ({ device, buffer }), `count` of `dtype`, in
// the dtype's typed array.
export function readBack({ device, buffer }, dtype, count) {
    if (count === 0) {
        return Promise.resolve(new (getDType(dtype).array)(0));
    }
    return inTurn(device, async () => {
        const values = device.read(buffer, dtype, count);
        await device.submit();
        return values;
    });
}

// Resolves to a new buffer on the device that holds `values` (a typed array of `dtype`).
export function upload(device, values, dtype) {
    return withBuffer(device, dtype, values.length, (buffer) => {
        device.write(buffer, values, dtype);
    });
}

// Resolves to a new buffer on the device of a tensor ({ device, buffer }) that holds a copy of
// its `count` values of `dtype`.
export function copyOnDevice({ device, buffer }, dtype, count) {
    return withBuffer(device, dtype, count, (target) => {
        device.copy(buffer, target, device.byteLength(dtype, count));
    });
}

/**
 * Resolves to a new buffer of `count` values of `dtype` on the device, after `fill(buffer)` has
 * queued the work that gives it its values (and what it returns has resolved), and the device has
 * done it; the buffer is freed if either fails. In a turn of the device.
 */
export function withBuffer(device, dtype, count, fill) {
    return inTurn(device, async () => {
        const buffer = allocateFor(device, dtype, count);
        try {
            if (count > 0) {
                await fill(buffer);
            }
            await device.submit();
        } catch (error) {
            device.free(buffer);
            throw error;
        }
        return buffer;
    });
}

// Draws a tensor on a device ({ device, buffer }) into a target there (its device's
// pixels.write(), core/tensor/pixels.js targetOf()), in a turn of the device.
export function drawOnDevice({ device, buffer }, layout, target) {
    return inTurn(device, async () => {
        device.pixels.write(buffer, layout, target);
        await device.submit();
    });
}
