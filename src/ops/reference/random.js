// Reference kernel of randomUniform, which draws with the Philox generator of core/random.js.

import { hashString, philox } from "../../core/random.js";
import { allocate, defineReferenceKernel } from "./registry.js";

// See the definition in ops/definitions/random.js for the order of the numbers.
defineReferenceKernel("randomUniform", ([step], { seed, stream }, output) => {
    const result = allocate(output);
    const key = [seed, hashString(stream)];
    const counter = step.data[0];
    for (let block = 0; block * 4 < result.length; block++) {
        const words = philox([block >>> 0, Math.floor(block / 2 ** 32) >>> 0, counter, 0], key);
        for (let word = 0; word < 4 && block * 4 + word < result.length; word++) {
            result[block * 4 + word] = (words[3 - word] >>> 8) * 2 ** -24;
        }
    }
    return result;
});
