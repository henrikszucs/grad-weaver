// Seeded random numbers from a counter-based generator (Philox4x32-10, Salmon et al. 2011).
// "Counter-based" means the n-th number is a pure function of (key, n). The same seed therefore
// gives the same numbers everywhere, and a GPU backend can compute any of them independently.
// See "Numerics and determinism" in docs/plans/2026-11-27-core-architecture.md.

const M0 = 0xd2511f53;
const M1 = 0xcd9e8d57;
const W0 = 0x9e3779b9;
const W1 = 0xbb67ae85;

// The high 32 bits of the 64-bit product of two unsigned 32-bit numbers.
// Done on 16-bit halves, so every intermediate value stays exact in a double.
function mulHigh(a, b) {
    const a0 = a & 0xffff;
    const a1 = a >>> 16;
    const b0 = b & 0xffff;
    const b1 = b >>> 16;
    const middle = a0 * b1 + a1 * b0 + Math.floor((a0 * b0) / 65536);
    return (a1 * b1 + Math.floor(middle / 65536)) >>> 0;
}

/**
 * One block of four 32-bit numbers.
 * - counter: four unsigned 32-bit numbers
 * - key:     two unsigned 32-bit numbers
 */
export function philox(counter, key) {
    let [c0, c1, c2, c3] = counter;
    let [k0, k1] = key;
    for (let round = 0; round < 10; round++) {
        if (round > 0) {
            k0 = (k0 + W0) >>> 0;
            k1 = (k1 + W1) >>> 0;
        }
        const high0 = mulHigh(M0, c0);
        const low0 = Math.imul(M0, c0) >>> 0;
        const high1 = mulHigh(M1, c2);
        const low1 = Math.imul(M1, c2) >>> 0;
        c0 = (high1 ^ c1 ^ k0) >>> 0;
        c1 = low1;
        c2 = (high0 ^ c3 ^ k1) >>> 0;
        c3 = low0;
    }
    return [c0, c1, c2, c3];
}

// A 32-bit hash of a string (FNV-1a). Gives each named use of a seed its own stream.
export function hashString(text) {
    let hash = 0x811c9dc5;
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
    #key;
    #block = 0;
    #buffer = [];

    constructor(seed = 0, name = "") {
        this.#key = [requireSeed(seed), hashString(name)];
    }

    // An unsigned 32-bit integer.
    uint32() {
        if (this.#buffer.length === 0) {
            this.#buffer = philox([this.#block >>> 0, Math.floor(this.#block / 2 ** 32) >>> 0, 0, 0], this.#key);
            this.#block++;
        }
        return this.#buffer.pop();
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
