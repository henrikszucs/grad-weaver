// What a call of a Computation or an eager op runs as: where it runs, from where its tensors are
// (or the resource a Computation names), and its signature, the key of its kept step: the
// resource, and for each argument a tensor's dtype and shape and whether it is fed on the device,
// or a number's dtype. A call with the signature of one before runs that call's step.

import { getResource } from "../../backend/resources.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { Tensor } from "../../core/tensor/index.js";

// True where a resource's device has memory of its own (a GPU).
export const onGpu = (id) => getResource(id).device.hostMemory === false;

// What an argument is, for a message.
export function describeArgument(value) {
    if (value === null || value === undefined) {
        return String(value);
    }
    if (Array.isArray(value)) {
        return "an array";
    }
    if (value instanceof SymbolicTensor) {
        return "a symbolic tensor, of an op builder";
    }
    return typeof value === "object" ? "an object" : `a ${typeof value}`;
}

/**
 * Where a call on `args` runs: { resource, onDevice }: the id of its resource, or null for the
 * default CPU resource (the one a model gets when it names none), and per argument true for a
 * tensor fed on that resource's device. `named`: the resource a Computation names, or undefined;
 * `onGpu(id)`: true where a resource's device has memory of its own. `what` names the caller in
 * messages. Throws a TypeError where its tensors are on two places (on the host and a GPU, or on
 * two GPUs), or on a GPU other than the one named, saying where each is and to move them with to().
 */
export function placeOf(args, named, onGpu, what) {
    const places = [...new Set(args.filter((argument) => argument instanceof Tensor).map((tensor) => tensor.resource))];
    if (named !== undefined) {
        const gpu = onGpu(named);
        const elsewhere = places.find((place) => place !== "host" && !(gpu && place === named));
        if (elsewhere !== undefined) {
            throw new TypeError(`${what} runs on resource "${named}", but a tensor given to it is on resource "${elsewhere}": move it with to("${named}"), or to("host"), first.`);
        }
        return { "resource": named, "onDevice": args.map((argument) => gpu && argument instanceof Tensor && argument.resource === named) };
    }
    if (places.length > 1) {
        const [first, second] = places.map((place) => (place === "host" ? "the host" : `resource "${place}"`));
        throw new TypeError(`${what} has tensors on two places, ${first} and ${second}: move them to one with to() first.`);
    }
    const place = places[0] ?? "host";
    if (place === "host") {
        return { "resource": null, "onDevice": args.map(() => false) };
    }
    return { "resource": place, "onDevice": args.map((argument) => argument instanceof Tensor) };
}

/**
 * The key of a signature: the resource, `head` (an eager op's name and attributes; "" for a
 * Computation) and each argument's part: a tensor's dtype and shape, and "d" where it is fed on the
 * device; a number's dtype (`numberDType(position)`).
 */
export function signatureKey(resource, head, args, onDevice, numberDType) {
    const parts = args.map((argument, position) => {
        if (argument instanceof Tensor) {
            return `${onDevice[position] ? "d" : "h"}${argument.dtype}[${argument.shape.join(",")}]`;
        }
        return typeof argument === "number" ? `n${numberDType(position)}` : "";
    });
    return `${resource}\u0000${head}\u0000${parts.join(";")}`;
}
