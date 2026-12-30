// Orders of a row of numbers on the host, as argSort gives them (ops/definitions/sort.js): NaN above
// every number, -0 and +0 equal, and numbers that tie in the order of their positions, the earlier
// first, from the largest or from the smallest. bestOf() finds the first of the largest by a scan,
// topOf() the k best by a binary heap, and orderOf() every position by a radix sort of float32
// bits, which keeps ties in order. generate()'s choice (model/generation/sampling.js) and the "js"
// kernel of argTopK (backend/js/kernels/top.js) use them. Element j of a row is
// values[first + j * stride].

// Whether the number at a comes before the number at b, from the largest or from the smallest.
function before(valueA, a, valueB, b, largest) {
    if (valueA !== valueA) {
        return valueB !== valueB ? a < b : largest;
    }
    if (valueB !== valueB) {
        return !largest;
    }
    if (valueA === valueB) {
        return a < b;
    }
    return largest ? valueA > valueB : valueA < valueB;
}

/** The position of the first largest number of a row of `count`, argMax's: the first NaN if any. */
export function bestOf(values, first, count, stride = 1) {
    let best = 0;
    let largest = values[first];
    if (largest !== largest) {
        return 0;
    }
    for (let j = 1; j < count; j++) {
        const value = values[first + j * stride];
        if (value !== value) {
            return j;
        }
        if (value > largest) {
            largest = value;
            best = j;
        }
    }
    return best;
}

/**
 * The positions of a row's `k` best numbers in order, the first k of orderOf(): an Int32Array. A
 * k small beside the row is kept in a heap whose root is the worst kept, so most numbers cost one
 * comparison; a larger one takes the whole order.
 */
export function topOf(values, first, count, k, largest, stride = 1) {
    if (k === 0) {
        return new Int32Array(0);
    }
    if (k * 8 > count) {
        return orderOf(values, first, count, largest, stride).slice(0, k);
    }
    const kept = new Float64Array(k);
    const at = new Int32Array(k);
    let size = 0;
    for (let j = 0; j < count; j++) {
        const value = values[first + j * stride];
        let slot;
        if (size < k) {
            // Up from the end while the parent comes before it: the parent goes down.
            slot = size++;
            while (slot > 0) {
                const parent = (slot - 1) >> 1;
                if (!before(kept[parent], at[parent], value, j, largest)) {
                    break;
                }
                kept[slot] = kept[parent];
                at[slot] = at[parent];
                slot = parent;
            }
        } else if (before(value, j, kept[0], at[0], largest)) {
            // In place of the worst kept, then down while the worse child comes after it.
            slot = 0;
            for (;;) {
                const left = 2 * slot + 1;
                if (left >= k) {
                    break;
                }
                const worse = left + 1 < k && before(kept[left], at[left], kept[left + 1], at[left + 1], largest) ? left + 1 : left;
                if (!before(value, j, kept[worse], at[worse], largest)) {
                    break;
                }
                kept[slot] = kept[worse];
                at[slot] = at[worse];
                slot = worse;
            }
        } else {
            continue;
        }
        kept[slot] = value;
        at[slot] = j;
    }
    const places = Array.from({ "length": size }, (_, index) => index);
    places.sort((a, b) => (before(kept[a], at[a], kept[b], at[b], largest) ? -1 : 1));
    return Int32Array.from(places, (index) => at[index]);
}

const bitsView = new Float32Array(1);
const bitsOf = new Uint32Array(bitsView.buffer);

// The keys of a row's numbers for orderOf(), a Uint32Array in which a smaller key comes first; or
// null where a number is not a float32 (a float64 model's scores).
function keysOf(values, first, count, largest, stride) {
    const keys = new Uint32Array(count);
    const exact = values instanceof Float32Array;
    for (let j = 0; j < count; j++) {
        const value = values[first + j * stride];
        if (value !== value) {
            // A NaN first from the largest, last from the smallest: keys no number has.
            keys[j] = largest ? 0 : 0xFFFFFFFF;
            continue;
        }
        if (!exact && Math.fround(value) !== value) {
            return null;
        }
        // -0 as +0; then the bits in the numbers' order: a negative's all flipped, a positive's sign.
        bitsView[0] = value === 0 ? 0 : value;
        const bits = bitsOf[0];
        const ordered = bits & 0x80000000 ? ~bits >>> 0 : (bits | 0x80000000) >>> 0;
        keys[j] = largest ? ~ordered >>> 0 : ordered;
    }
    return keys;
}

/**
 * Every position of a row in order, from the largest or the smallest: an Int32Array. Numbers that
 * are float32s are sorted by their bits in three stable passes of 11 bits; others (float64s) with
 * a comparison function, the same order.
 */
export function orderOf(values, first, count, largest, stride = 1) {
    const keys = keysOf(values, first, count, largest, stride);
    if (keys === null) {
        const order = Array.from({ "length": count }, (_, j) => j);
        order.sort((a, b) => (before(values[first + a * stride], a, values[first + b * stride], b, largest) ? -1 : 1));
        return Int32Array.from(order);
    }
    let order = new Int32Array(count);
    let other = new Int32Array(count);
    for (let j = 0; j < count; j++) {
        order[j] = j;
    }
    const counts = new Uint32Array(2048);
    for (const shift of [0, 11, 22]) {
        counts.fill(0);
        for (let index = 0; index < count; index++) {
            counts[(keys[order[index]] >>> shift) & 0x7FF]++;
        }
        let sum = 0;
        for (let digit = 0; digit < 2048; digit++) {
            const here = counts[digit];
            counts[digit] = sum;
            sum += here;
        }
        for (let index = 0; index < count; index++) {
            const j = order[index];
            other[counts[(keys[j] >>> shift) & 0x7FF]++] = j;
        }
        [order, other] = [other, order];
    }
    return order;
}
