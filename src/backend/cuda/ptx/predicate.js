// Small branches of a written kernel (writer.js) as straight lines of instructions under their
// predicates (if-conversion), once its lines are written (index.js). ptxas leaves a branch around
// a few instructions a branch: each load of a tiled product's tile waited for the one before it,
// behind its bounds' checks, and ResNet-50's convolutions took twice as long as on "vulkan" (whose
// compiler predicates them). So, over the kernel's blocks (blocks.js), until nothing changes:
// blocks nothing reaches are dropped, a block of nothing but a jump is jumped past, a block that
// only one jumps to joins it, and a branch around one or two small blocks of instructions that
// join again (a triangle, a diamond) becomes those instructions, run under its predicate or
// speculated (speculate.js).

import { predecessorsOf } from "./blocks.js";
import { guarded } from "./speculate.js";

const BOOL = { "kind": "bool" };
// The instructions of a side of a branch that it is written as at most: more than one of
// ResNet-50's convolutions' loads, inlined (about 50); a larger side keeps its branch.
const LIMIT = 96;
const GUARD = /^@(!?)(%p\d+) (.*)$/;

// Barriers, fences, atomics and traps keep their branches.
const predicable = (line) => !/^(?:bar\.|membar|fence|atom|trap)/.test(line.replace(GUARD, "$3"));

// Writes the branch that ends `head` as its sides' instructions under its predicate where they
// are small blocks that join again; true if it did.
function convert(w, head, byLabel, counts, setters) {
    const { pred, negated, target, next } = head.term;
    const side = (label) => {
        const block = byLabel.get(label);
        const simple = block !== head && counts.get(label) === 1 && block.term.pred === undefined && !block.term.end;
        return simple && block.body.length <= LIMIT && block.body.every(predicable) ? block : null;
    };
    const [yes, no] = [side(target), side(next)];
    let parts;
    let join;
    if (yes !== null && no !== null && yes.term.target === no.term.target) {
        [parts, join] = [[[yes, negated], [no, !negated]], yes.term.target];
    } else if (yes !== null && yes.term.target === next) {
        [parts, join] = [[[yes, negated]], next];
    } else if (no !== null && no.term.target === target) {
        [parts, join] = [[[no, !negated]], target];
    } else {
        return false;
    }
    // A predicate the sides may set again is kept as it was at the branch.
    let kept = pred;
    const named = new RegExp(`${pred}(?!\\d)`);
    if (parts.some(([block]) => block.body.some((line) => named.test(line)))) {
        kept = w.reg(BOOL);
        head.body.push(`mov.pred ${kept}, ${pred};`);
    }
    for (const [block, not] of parts) {
        head.body.push(...guarded(w, block.body, kept, not, setters));
        byLabel.delete(block.label);
    }
    head.term = { "target": join };
    return true;
}

// One change to the blocks (see the top); false where there is none left.
function simplify(w, blocks, byLabel, setters) {
    const counts = new Map([...predecessorsOf(blocks)].map(([label, from]) => [label, from.length]));
    for (const block of blocks) {
        const { term } = block;
        if (counts.get(block.label) === 0) {
            byLabel.delete(block.label);
            return true;
        }
        if (term.pred !== undefined && term.target === term.next) {
            block.term = { "target": term.target };
            return true;
        }
        if (term.pred === undefined && !term.end && term.target !== block.label) {
            if (block.body.length === 0 && block !== blocks[0]) {
                for (const each of blocks) {
                    for (const key of ["target", "next"]) {
                        if (each.term[key] === block.label) {
                            each.term[key] = term.target;
                        }
                    }
                }
                return true;
            }
            const after = byLabel.get(term.target);
            if (counts.get(term.target) === 1 && !after.term.end) {
                block.body.push(...after.body);
                block.term = after.term;
                byLabel.delete(after.label);
                return true;
            }
        }
        if (term.pred !== undefined && convert(w, block, byLabel, counts, setters)) {
            return true;
        }
    }
    return false;
}

/**
 * Writes the small branches of a kernel's blocks (blocks.js) as instructions under predicates;
 * `setters` counts the setters of each register (speculate.js). Returns the blocks left, in order.
 */
export function predicate(w, blocks, setters) {
    let left = blocks;
    const byLabel = new Map(left.map((block) => [block.label, block]));
    while (simplify(w, left, byLabel, setters)) {
        left = left.filter((block) => byLabel.has(block.label));
    }
    return left;
}
