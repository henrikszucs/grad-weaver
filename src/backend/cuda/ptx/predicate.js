// Small branches of a written kernel (writer.js) as straight lines of instructions under their
// predicates (if-conversion), once its lines are written (index.js). ptxas leaves a branch around
// a few instructions a branch: each load of a tiled product's tile waited for the one before it,
// behind its bounds' checks, and ResNet-50's convolutions took twice as long as on "vulkan" (whose
// compiler predicates them). So, over the kernel's blocks (blocks.js), until nothing changes:
// blocks nothing reaches are dropped, a block of nothing but a jump is jumped past, a block that
// only one jumps to joins it, and a branch around one or two small blocks of instructions that
// join again (a triangle, a diamond) becomes those instructions, run under its predicate or
// speculated (speculate.js). One change at a time, the first that the blocks take from the top:
// what goes to each block is kept as they change, and the next change is looked for from the
// first block that the last can have made changeable (Flow). Counted again and looked over from
// the first block for each change, a kernel finished by MobileNet's hardswish (64 of them inlined,
// 2,792 blocks, 2,743 changes) took 625 ms to write.

import { predecessorsOf, successors } from "./blocks.js";
import { firstSetters, guarded } from "./speculate.js";

const BOOL = { "kind": "bool" };
// The instructions of a side of a branch that it is written as at most: more than one of
// ResNet-50's convolutions' loads, inlined (about 50); a larger side keeps its branch.
const LIMIT = 96;
const GUARD = /^@(!?)(%p\d+) (.*)$/;

// Barriers, fences, atomics and traps keep their branches.
const predicable = (line) => !/^(?:bar\.|membar|fence|atom|trap)/.test(line.replace(GUARD, "$3"));

/**
 * A kernel's blocks as they change: each block left by its label, the labels of the blocks that go
 * to each (predecessorsOf()'s lists, the first block's holding null), and `first`, the place from
 * which a change is looked for. The blocks before it take none: each rule looks at a block and
 * those it goes to, so a change can make changeable only the blocks it changed, those whose count
 * of what goes to them it changed, and the blocks that go to either (touch()).
 */
class Flow {
    first = 0;

    constructor(blocks) {
        this.blocks = blocks;
        this.byLabel = new Map(blocks.map((block) => [block.label, block]));
        this.places = new Map(blocks.map((block, place) => [block.label, place]));
        this.from = predecessorsOf(blocks);
    }

    count(label) {
        return this.from.get(label).length;
    }

    // `source` goes to `label` once less (unlink) or once more (link).
    unlink(source, label) {
        const list = this.from.get(label);
        list.splice(list.indexOf(source), 1);
    }

    link(source, label) {
        this.from.get(label).push(source);
    }

    // After a change at `place` to the blocks of `labels` or to what goes to them: the next change
    // is looked for from the first of those blocks and of those that go to them, or from `place`.
    touch(place, ...labels) {
        let first = place;
        for (const label of labels) {
            for (const each of [label, ...this.from.get(label)]) {
                if (each !== null && this.byLabel.has(each)) {
                    first = Math.min(first, this.places.get(each));
                }
            }
        }
        this.first = first;
    }
}

// Writes the branch that ends `head` as its sides' instructions under its predicate where they
// are small blocks that join again; true if it did.
function convert(w, head, flow, setters) {
    const { pred, negated, target, next } = head.term;
    const side = (label) => {
        const block = flow.byLabel.get(label);
        const simple = block !== head && flow.count(label) === 1 && block.term.pred === undefined && !block.term.end;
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
    // The first setters that run unguarded, of the sides together: an if's and its else's value.
    const firsts = firstSetters(parts.map(([block]) => block.body), setters);
    parts.forEach(([block, not], k) => {
        head.body.push(...guarded(w, block.body, kept, not, setters, firsts[k]));
        flow.unlink(block.label, join);
        flow.byLabel.delete(block.label);
    });
    // The head goes to the join alone, where it went to the sides (or to a side and the join).
    flow.unlink(head.label, target);
    flow.unlink(head.label, next);
    flow.link(head.label, join);
    head.term = { "target": join };
    return true;
}

// Makes the first change the blocks take from `flow.first` on (see the top); false where there is
// none left.
function simplify(w, flow, setters) {
    const { blocks, byLabel } = flow;
    for (let place = flow.first; place < blocks.length; place++) {
        const block = blocks[place];
        const { label, term } = block;
        if (!byLabel.has(label)) {
            continue;
        }
        if (flow.count(label) === 0) {
            const after = successors(block);
            after.forEach((each) => flow.unlink(label, each));
            byLabel.delete(label);
            flow.touch(place, ...after);
            return true;
        }
        if (term.pred !== undefined && term.target === term.next) {
            flow.unlink(label, term.target);
            block.term = { "target": term.target };
            flow.touch(place, label, term.target);
            return true;
        }
        if (term.pred === undefined && !term.end && term.target !== label) {
            if (block.body.length === 0 && place !== 0) {
                // What goes to it goes past it.
                const sources = [...new Set(flow.from.get(label))];
                for (const source of sources) {
                    const each = byLabel.get(source);
                    for (const key of ["target", "next"]) {
                        if (each.term[key] === label) {
                            each.term[key] = term.target;
                            flow.unlink(source, label);
                            flow.link(source, term.target);
                        }
                    }
                }
                flow.touch(place, label, term.target, ...sources);
                return true;
            }
            const after = byLabel.get(term.target);
            if (flow.count(term.target) === 1 && !after.term.end) {
                block.body.push(...after.body);
                block.term = after.term;
                flow.unlink(label, after.label);
                successors(after).forEach((each) => {
                    flow.unlink(after.label, each);
                    flow.link(label, each);
                });
                byLabel.delete(after.label);
                flow.touch(place, label);
                return true;
            }
        }
        if (term.pred !== undefined && convert(w, block, flow, setters)) {
            flow.touch(place, label, block.term.target);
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
    const flow = new Flow(blocks);
    while (simplify(w, flow, setters)) {
        // One change at a time (see the top).
    }
    return blocks.filter((block) => flow.byLabel.has(block.label));
}
