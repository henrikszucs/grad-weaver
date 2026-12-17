// The instructions of a side of a branch as predicate.js writes it, under the branch's predicate:
// what of them runs whatever the predicate (speculated), and what only where it holds. ptxas
// handles neither well where all of them run under it: a register set in part (under a predicate)
// is a dependence on its value before, and a load under a predicate waits for the loads before it
// (a tiled convolution's tile loaded behind its bounds' checks took 0.45 ms where the same loads
// unguarded took 0.29). So an instruction that does nothing but set a register that the kernel sets
// nowhere else runs unguarded: what it sets is read only after it, on its side. A load of global
// memory that sets such registers runs unguarded too, from an address that is `fallback` (an
// array of the module's, of zeros) where the predicate does not hold, so that it never reads
// outside a buffer. The rest (stores, loads of shared and local memory, what sets a register that
// is set elsewhere too: a phi's temporary, a variable) runs under the predicate, and a line under
// a predicate of its own under both (and.pred).

const BOOL = { "kind": "bool" };
const U64 = { "kind": "int", "width": 64, "signed": false };
const GUARD = /^@(!?)(%p\d+) (.*)$/;
// The registers an instruction sets: one, or a vector's.
const SETS = /^(?:@!?%p\d+ )?[a-z][\w.]* (\{[^}]*\}|%\w+)[,;]/;
const setsOf = (line) => SETS.exec(line)?.[1].replace(/[{}\s]/g, "").split(",") ?? [];
// Instructions that do nothing but set their register: all but memory's (a parameter's aside).
const PURE = /^(?!ld\.(?!param)|st\.|atom|red\.|bar|membar|fence|trap|call)/;
// True for an instruction that does nothing but set its registers, under no predicate.
const pure = (line) => !GUARD.test(line) && PURE.test(line);
// A load of global memory: its registers (one, or a vector's), its address and offset.
const GLOBAL_LOAD = /^(ld\.global\S*) (\{[^}]*\}|%\w+), \[(%\w+)(?:\+(\d+))?\];$/;
const FALLBACK = "fallback";
// Bytes of the fallback array: more than the widest load reads.
const FALLBACK_BYTES = 64;

/** How many instructions of `lines` set each register. */
export function settersOf(lines) {
    const counts = new Map();
    for (const set of lines.flatMap((line) => setsOf(line.trim()))) {
        counts.set(set, (counts.get(set) ?? 0) + 1);
    }
    return counts;
}

// The register that holds the fallback array's address, declared (in the module, and set in the
// preamble) as it is first asked for.
function fallbackOf(w) {
    if (w.fallback === undefined) {
        w.fallback = w.reg(U64);
        w.declarations.push(`.global .align 16 .b8 ${FALLBACK}[${FALLBACK_BYTES}];`);
        w.preamble.push(`    mov.u64 ${w.fallback}, ${FALLBACK};`);
    }
    return w.fallback;
}

/**
 * The lines of `side` under predicate `pred` (negated or not), as the instructions of the block
 * that branched to it; `setters` counts the setters of each register of the kernel (settersOf()).
 */
export function guarded(w, side, pred, negated, setters) {
    const lines = [];
    const once = (reg) => (setters.get(reg) ?? 1) === 1;
    // An inner predicate ("!%p13") -> that of both, until the inner one is set again.
    const both = new Map();
    for (const line of side) {
        const inner = GUARD.exec(line);
        const sets = setsOf(line);
        const load = inner === null ? GLOBAL_LOAD.exec(line) : null;
        if (sets.length === 1 && once(sets[0]) && pure(line)) {
            lines.push(line);
        } else if (load !== null && sets.every(once)) {
            const [, instruction, regs, address, offset] = load;
            let from = address;
            if (offset !== undefined) {
                from = w.reg(U64);
                lines.push(`add.u64 ${from}, ${address}, ${offset};`);
            }
            const safe = w.reg(U64);
            const [yes, no] = negated ? [fallbackOf(w), from] : [from, fallbackOf(w)];
            lines.push(`selp.b64 ${safe}, ${yes}, ${no}, ${pred};`, `${instruction} ${regs}, [${safe}];`);
        } else if (inner === null) {
            lines.push(`@${negated ? "!" : ""}${pred} ${line}`);
        } else {
            const key = `${inner[1]}${inner[2]}`;
            if (!both.has(key)) {
                const [outer, own] = [[pred, negated], [inner[2], inner[1] === "!"]].map(([reg, not]) => {
                    if (!not) {
                        return reg;
                    }
                    const flipped = w.reg(BOOL);
                    lines.push(`not.pred ${flipped}, ${reg};`);
                    return flipped;
                });
                const reg = w.reg(BOOL);
                lines.push(`and.pred ${reg}, ${outer}, ${own};`);
                both.set(key, reg);
            }
            lines.push(`@${both.get(key)} ${inner[3]}`);
        }
        for (const set of sets) {
            both.delete(set);
            both.delete(`!${set}`);
        }
    }
    return lines;
}
