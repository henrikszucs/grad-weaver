// Reference kernel of randomUniform, which draws with the Philox generator of core/random.js.

import { hashString, philoxInto, uniformOf } from "../../core/random.js";
import { allocate, defineReferenceKernel } from "./registry.js";

// See the definition in ops/definitions/random.js for the order of the numbers.
defineReferenceKernel("randomUniform", ([step], { seed, stream }, output) => {
    const result = allocate(output);
    const stream32 = hashString(stream);
    const counter = step.data[0];
    const words = new Uint32Array(4);
    for (let block = 0; block * 4 < result.length; block++) {
        philoxInto(block >>> 0, Math.floor(block / 2 ** 32) >>> 0, counter, 0, seed, stream32, words);
        for (let i = block * 4; i < block * 4 + 4 && i < result.length; i++) {
            result[i] = uniformOf(words, i);
        }
    }
    return result;
});
