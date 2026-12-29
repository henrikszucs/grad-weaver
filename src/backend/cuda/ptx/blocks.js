// A written kernel's lines (writer.js) as blocks, for the passes over them once it is written
// (index.js: predicate.js), and back: a block is { label, body, term }, its body its
// instructions (without indentation), its term where it goes: { target } (a jump), { target,
// pred, negated, next } (a branch to target where the predicate holds, else to next), or { end:
// true } (the kernel's ret, after the lines). Every block gets a label ($B<n> where it had none),
// and every fall-through a jump, which linesOf() leaves out again where it goes to the block after.

const LABEL = /^(\$\w+):$/;
const BRANCH = /^\s*(?:@(!?)(%p\d+) )?bra (\$\w+);$/;
const END = "$END";

/** The blocks of a kernel's lines, in their order. */
export function blocksOf(lines) {
    const blocks = [];
    let made = 0;
    let block = null;
    let pending = null;
    const open = (label) => {
        block = { label, "body": [], "term": null };
        blocks.push(block);
        if (pending !== null) {
            pending.next = label;
            pending = null;
        }
    };
    open(`$B${made++}`);
    for (const line of lines) {
        const label = LABEL.exec(line);
        if (label !== null) {
            block.term ??= { "target": label[1] };
            open(label[1]);
            continue;
        }
        if (block.term !== null) {
            open(`$B${made++}`);
        }
        const branch = BRANCH.exec(line);
        if (branch === null) {
            block.body.push(line.trim());
        } else if (branch[2] === undefined) {
            block.term = { "target": branch[3] };
        } else {
            block.term = { "target": branch[3], "pred": branch[2], "negated": branch[1] === "!", "next": null };
            pending = block.term;
        }
    }
    block.term ??= { "target": END };
    open(END);
    block.term = { "end": true };
    return blocks;
}

/** The labels a block goes to: none at the end, its target, and after a branch the block after it. */
export const successors = ({ term }) => (term.end ? [] : (term.pred === undefined ? [term.target] : [term.target, term.next]));

/** The labels of the blocks that go to each block (the first block's list holds null too: the kernel starts there). */
export function predecessorsOf(blocks) {
    const found = new Map(blocks.map((block) => [block.label, []]));
    found.get(blocks[0].label).push(null);
    for (const block of blocks) {
        successors(block).forEach((label) => found.get(label).push(block.label));
    }
    return found;
}

/** The blocks as lines again: a jump to the block after is left out, and a label nothing jumps to. */
export function linesOf(blocks) {
    const jumps = blocks.map((block, k) => {
        const after = blocks[k + 1]?.label;
        const { term } = block;
        if (term.end) {
            return [];
        }
        const jump = term.target === after ? [] : [{ "label": term.target, "line": `bra ${term.target};` }];
        if (term.pred === undefined) {
            return jump;
        }
        const branch = { "label": term.target, "line": `@${term.negated ? "!" : ""}${term.pred} bra ${term.target};` };
        return [branch, ...(term.next === after ? [] : [{ "label": term.next, "line": `bra ${term.next};` }])];
    });
    const reached = new Set(jumps.flat().map(({ label }) => label));
    return blocks.flatMap((block, k) => [
        ...(reached.has(block.label) ? [`${block.label}:`] : []),
        ...[...block.body, ...jumps[k].map(({ line }) => line)].map((line) => `    ${line}`)
    ]);
}
