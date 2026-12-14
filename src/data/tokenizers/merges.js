// Byte-pair merging: the table of a merges file, and the merging of one word. A word starts as
// its bytes, one symbol each; the pair of neighbours that the file lists first is joined into one
// symbol, the leftmost such pair first, until no pair of neighbours is listed. A short word is
// merged by scanning it for the best pair each time; a long one (a megabyte of letters without a
// space is one word) through a heap of its pairs, in n log n, with the same result.

import { BYTE_CHARACTERS } from "./bytes.js";

// Pairs are looked up by one number: left * RADIX + right.
const RADIX = 0x200000;
// Up to this many symbols a word is merged by scanning.
const SHORT = 24;

/** The pairs of a merges file: its text (a first line "#version" passed over), its lines, or pairs. */
export function readMerges(merges) {
    const lines = typeof merges === "string" ? merges.split("\n") : merges;
    if (!Array.isArray(lines)) {
        throw new TypeError("The merges must be the text of a merges file, its lines, or pairs of symbols.");
    }
    const pairs = [];
    lines.forEach((line, index) => {
        if (Array.isArray(line)) {
            pairs.push(line);
            return;
        }
        const text = String(line).replace(/\r$/, "");
        if (text === "" || (index === 0 && text.startsWith("#version"))) {
            return;
        }
        pairs.push(text.split(" "));
    });
    for (const pair of pairs) {
        if (pair.length !== 2 || typeof pair[0] !== "string" || typeof pair[1] !== "string" || pair[0] === "" || pair[1] === "") {
            throw new TypeError(`A merge must be two symbols with a space between them, not ${JSON.stringify(pair)}.`);
        }
    }
    return pairs;
}

export class Merges {
    /** The symbols by number: the 256 bytes, with a `suffix` the 256 bytes that end a word, then the merged. */
    symbols = BYTE_CHARACTERS.slice();
    #ranks = new Map();
    #merged = [];

    /** `pairs` in the order of their file; `suffix` is what marks a word's last symbol ("</w>"), or "". */
    constructor(pairs, suffix) {
        if (suffix !== "") {
            this.symbols.push(...BYTE_CHARACTERS.map((character) => character + suffix));
        }
        const numbers = new Map(this.symbols.map((symbol, number) => [symbol, number]));
        const numberOf = (symbol) => {
            if (!numbers.has(symbol)) {
                numbers.set(symbol, this.symbols.push(symbol) - 1);
            }
            return numbers.get(symbol);
        };
        for (const [left, right] of pairs) {
            const key = numberOf(left) * RADIX + numberOf(right);
            if (!this.#ranks.has(key)) {
                this.#ranks.set(key, this.#merged.length);
                this.#merged.push(numberOf(left + right));
            }
        }
    }

    /** Merges a word, an array of symbols (changed in place), and returns its symbols. */
    merge(word) {
        return word.length <= SHORT ? this.#scan(word) : this.#heap(word);
    }

    #scan(word) {
        let length = word.length;
        while (length > 1) {
            let best = Infinity;
            let at = -1;
            for (let index = 0; index + 1 < length; index++) {
                const rank = this.#ranks.get(word[index] * RADIX + word[index + 1]);
                if (rank < best) {
                    best = rank;
                    at = index;
                }
            }
            if (at < 0) {
                break;
            }
            word[at] = this.#merged[best];
            word.copyWithin(at + 1, at + 2, length);
            length--;
        }
        return word.subarray(0, length);
    }

    // Each entry of the heap is a pair as it was when pushed, rank * n + the place of its left
    // symbol: the smallest is the best rank, leftmost. One whose pair has changed since is dropped.
    #heap(word) {
        const count = word.length;
        const next = Int32Array.from(word, (_, index) => index + 1);
        const previous = Int32Array.from(word, (_, index) => index - 1);
        const heap = [];
        const push = (left) => {
            const rank = this.#ranks.get(word[left] * RADIX + word[next[left]]);
            if (rank !== undefined) {
                pushHeap(heap, rank * count + left);
            }
        };
        for (let index = 0; index + 1 < count; index++) {
            push(index);
        }
        while (heap.length > 0) {
            const key = popHeap(heap);
            const left = key % count;
            const rank = (key - left) / count;
            const right = next[left];
            if (word[left] < 0 || right >= count || this.#ranks.get(word[left] * RADIX + word[right]) !== rank) {
                continue;
            }
            word[left] = this.#merged[rank];
            word[right] = -1;
            next[left] = next[right];
            if (next[left] < count) {
                previous[next[left]] = left;
                push(left);
            }
            if (previous[left] >= 0) {
                push(previous[left]);
            }
        }
        let length = 0;
        for (let index = 0; index < count; index = next[index]) {
            word[length++] = word[index];
        }
        return word.subarray(0, length);
    }
}

function pushHeap(heap, key) {
    let child = heap.push(key) - 1;
    while (child > 0) {
        const parent = (child - 1) >> 1;
        if (heap[parent] <= key) {
            break;
        }
        heap[child] = heap[parent];
        child = parent;
    }
    heap[child] = key;
}

function popHeap(heap) {
    const top = heap[0];
    const key = heap.pop();
    const count = heap.length;
    if (count > 0) {
        let parent = 0;
        for (let child = 1; child < count; child = 2 * parent + 1) {
            if (child + 1 < count && heap[child + 1] < heap[child]) {
                child++;
            }
            if (heap[child] >= key) {
                break;
            }
            heap[parent] = heap[child];
            parent = child;
        }
        heap[parent] = key;
    }
    return top;
}
