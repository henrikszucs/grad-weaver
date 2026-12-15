// Typed arrays of 4 GiB or more in a job that is posted to a worker (pool.js). An engine's
// structured clone may keep a view's offset and length in 32 bits: V8 (Node 26, Chromium 159)
// posts a Float32Array of 4.6 GiB over a SharedArrayBuffer as its first 73 million elements, and
// one that starts 4.5 GiB into a buffer as one that starts 0.5 GiB in, without an error, so that
// a worker computed with other values than the calling thread (a "js" product of such a weight
// gave NaN on more than one thread). The buffer itself arrives whole. So such an array is posted
// as its parts, and the worker makes the view again.

const LIMIT = 2 ** 32;
const TYPES = [Float32Array, Float64Array, Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array, Int32Array, Uint32Array, BigInt64Array, BigUint64Array];
if (typeof Float16Array === "function") {
    TYPES.push(Float16Array);
}

const isWide = (value) => ArrayBuffer.isView(value) && (value.byteOffset >= LIMIT || value.byteLength >= LIMIT);
const isPlain = (value) => value !== null && typeof value === "object" && !ArrayBuffer.isView(value) && (Array.isArray(value) || Object.getPrototypeOf(value) === Object.prototype);

// `value` with each of its parts (an array's items, a plain object's entries) given by `change`,
// or `value` itself where none changed.
function mapped(value, change) {
    const changed = change(value);
    if (changed !== value || !isPlain(value)) {
        return changed;
    }
    let same = true;
    const parts = (Array.isArray(value) ? value : Object.entries(value)).map((part) => {
        const next = Array.isArray(value) ? mapped(part, change) : [part[0], mapped(part[1], change)];
        same &&= Array.isArray(value) ? next === part : next[1] === part[1];
        return next;
    });
    return same ? value : (Array.isArray(value) ? parts : Object.fromEntries(parts));
}

/**
 * A job as it is posted: each typed array of 4 GiB or more, or from 4 GiB on in its buffer, as
 * { wideArray: [type, buffer, byteOffset, length] }. The job itself where it has none.
 */
export function posted(job) {
    return mapped(job, (value) => (isWide(value) ? { "wideArray": [TYPES.indexOf(value.constructor), value.buffer, value.byteOffset, value.length] } : value));
}

/** A job as a worker computes it: what posted() made of it, with the typed arrays made again. */
export function received(job) {
    return mapped(job, (value) => {
        if (!isPlain(value) || !Array.isArray(value.wideArray)) {
            return value;
        }
        const [type, buffer, byteOffset, length] = value.wideArray;
        return new TYPES[type](buffer, byteOffset, length);
    });
}
