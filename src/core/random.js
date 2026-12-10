// Seeded random numbers from a counter-based generator (Philox4x32-10, Salmon et al. 2011).
// "Counter-based" means the n-th number is a pure function of (key, n). The same seed therefore
// gives the same numbers everywhere, and a GPU backend can compute any of them independently.
// See "Numerics and determinism" in docs/plans/2026-11-27-core-architecture.md.

const M0 = 0xd2511f53;
const M1 = 0xcd9e8d57;
const W0 = 0x9e3779b9;
const W1 = 0xbb67ae85;

/**
 * One block of four 32-bit numbers, into out[0] to out[3] (a Uint32Array, always: V8 makes the
 * function half as fast once it has also seen an array), without making arrays: for the kernels,
 * which draw many. The counter is c0 to c3, the key k0 and k1, all unsigned 32-bit numbers.
 *
 * The high 32 bits of a 64-bit product a * b are found from the product in a double, which is
 * within 2^11 of the exact one: less the low 32 bits (Math.imul), that is within 2^12 of the high
 * word times 2^32, so it is the high word to within 2^-20 once divided by 2^32, and adding 0.5
 * and truncating finds it exactly: with no arrays made, three times as fast as products of
 * 16-bit halves were.
 */
export function philoxInto(c0, c1, c2, c3, k0, k1, out) {
    for (let round = 0; round < 10; round++) {
        const low0 = Math.imul(M0, c0) >>> 0;
        const high0 = ((M0 * c0 - low0) * 2 ** -32 + 0.5) >>> 0;
        const low1 = Math.imul(M1, c2) >>> 0;
        const high1 = ((M1 * c2 - low1) * 2 ** -32 + 0.5) >>> 0;
        c0 = (high1 ^ c1 ^ k0) >>> 0;
        c1 = low1;
        c2 = (high0 ^ c3 ^ k1) >>> 0;
        c3 = low0;
        k0 = (k0 + W0) >>> 0;
        k1 = (k1 + W1) >>> 0;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
    return out;
}

// The block that philox() computes.
const WORDS = new Uint32Array(4);

/**
 * One block of four 32-bit numbers.
 * - counter: four unsigned 32-bit numbers
 * - key:     two unsigned 32-bit numbers
 */
export function philox([c0, c1, c2, c3], [k0, k1]) {
    return [...philoxInto(c0, c1, c2, c3, k0, k1, WORDS)];
}

/**
 * Number i of a draw of the op randomUniform (ops/definitions/random.js), from `words`, its block
 * floor(i / 4) as philoxInto() gives it: the top 24 bits of word 3 - (i mod 4), times 2^-24.
 */
export const uniformOf = (words, i) => (words[3 - (i % 4)] >>> 8) * 2 ** -24;

// A 32-bit hash of a string (FNV-1a), from FNV's offset basis or another `start`. Gives each
// named use of a seed its own stream, and graphs their fingerprints (graph/serialize.js).
export function hashString(text, start = 0x811c9dc5) {
    let hash = start;
    for (let i = 0; i < text.length; i++) {
        hash = Math.imul(hash ^ text.charCodeAt(i), 0x01000193) >>> 0;
    }
    return hash;
}

// A seed is an unsigned 32-bit integer. Anything else is rejected, because it would silently
// become another seed (1.7 and 2^32 + 1 would both be seed 1).
export function requireSeed(seed, what = "A seed") {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
        throw new TypeError(`${what} must be an integer from 0 to 4294967295.`);
    }
    return seed;
}

/**
 * A stream of random numbers. Streams with the same seed and name give the same numbers;
 * different names give unrelated ones.
 *
 * The exact sequence is part of the format, because another backend must be able to produce
 * the same numbers: block n is philox([n mod 2^32, floor(n / 2^32), 0, 0], [seed, hash(name)]),
 * and the four words of a block are handed out last word first.
 *
 * normal() uses Math.log and Math.cos, which JavaScript engines may round differently in the
 * last bit. Starting weights are therefore identical within one engine, and equal up to
 * rounding between engines.
 */
export class Random {
    #seed;
    #stream;
    #block = 0;
    // The block being handed out, and how many of its words are left (philoxInto() fills it: no
    // arrays made per block, which made a draw three times as fast).
    #words = new Uint32Array(4);
    #left = 0;

    constructor(seed = 0, name = "") {
        this.#seed = requireSeed(seed);
        this.#stream = hashString(name);
    }

    // An unsigned 32-bit integer.
    uint32() {
        if (this.#left === 0) {
            philoxInto(this.#block >>> 0, Math.floor(this.#block / 2 ** 32) >>> 0, 0, 0, this.#seed, this.#stream, this.#words);
            this.#block++;
            this.#left = 4;
        }
        return this.#words[--this.#left];
    }

    // Uniform in the open interval (0, 1).
    uniform() {
        return (this.uint32() + 0.5) / 2 ** 32;
    }

    // Normally distributed with mean 0 and standard deviation 1 (Box-Muller).
    normal() {
        return Math.sqrt(-2 * Math.log(this.uniform())) * Math.cos(2 * Math.PI * this.uniform());
    }

    // An integer from 0 up to, but not including, `limit`.
    below(limit) {
        return Math.floor(this.uniform() * limit);
    }

    // Shuffles an array in place (Fisher-Yates) and returns it.
    shuffle(items) {
        for (let i = items.length - 1; i > 0; i--) {
            const j = this.below(i + 1);
            [items[i], items[j]] = [items[j], items[i]];
        }
        return items;
    }
}
