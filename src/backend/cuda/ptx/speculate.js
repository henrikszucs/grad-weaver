// The instructions of a side of a branch as predicate.js writes it, under the branch's predicate:
// what of them runs whatever the predicate (speculated), and what only where it holds. ptxas
// handles neither well where all of them run under it: a register set in part (under a predicate)
// is a dependence on its value before, and a load under a predicate waits for the loads before it
// (a tiled convolution's tile loaded behind its bounds' checks took 0.45 ms where the same loads
// unguarded took 0.29). So an instruction that does nothing but set a register that the kernel sets
// nowhere else runs unguarded: what it sets is read only after it, on its side. A load of global
// memory that sets such registers runs unguarded too, from an address that is `fallback` (an
// array of the module's, of zeros) where the predicate does not hold, so that it never reads
// outside a buffer. The first instruction that sets a register which only the branch's sides set
// (one side, or an if and its else), and which no side reads before it sets it there, runs
// unguarded too, where it does nothing but set it (an if's value before its else's, the multiply
// that exp's ex2 then works on): a register set only in part keeps alive the value it held
// before, from the kernel's start where nothing set it, through its loops. A tiled convolution
// whose 64 stores a block were each finished by a batch normalization and a swish
// (../../webgpu/shaders/finish.js) kept 192 such registers through its product's loop, and ptxas
// spilled 1,260 bytes of them; with a hardswish, whose min and max are chains of ifs and elses,
// 872. The register's value before the branch is never read (the code is SPIR-V's, of single
// assignments): its sides alone set it, and read it only after they set it. The rest (stores,
// loads of shared and local memory, what sets a register that is set elsewhere too: a phi's
// temporary, a variable) runs under the predicate, and a line under a predicate of its own under
// both (and.pred).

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
// An instruction's operands, after the register it sets.
const OPERANDS = /^[a-z][\w.]* (?:\{[^}]*\}|%\w+)[,;]/;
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

// The registers an instruction reads: its guard's, and its operands' after those it sets.
function readsOf(line) {
    const instruction = line.replace(GUARD, "$3");
    const operands = setsOf(instruction).length > 0 ? instruction.replace(OPERANDS, "") : instruction.replace(/^\S+/, "");
    return [...(GUARD.exec(line)?.slice(2, 3) ?? []), ...(operands.match(/%\w+/g) ?? [])];
}

/**
 * The lines of a branch's sides that run unguarded as the first setters of their registers (see
 * the top): `parts`, the sides' lines in the order they are written (one side, or two that join
 * again: an if and its else, whose registers' setters are in both); an Array of a Map for each
 * side, index -> the instruction without its guard. For each register that only these sides set
 * (`setters`), that no side reads before it sets it there (a side that sets it after the first
 * must not see the first's value, which it would not have seen), and whose first setter does
 * nothing but set it.
 */
export function firstSetters(parts, setters) {
    const counts = new Map();
    const first = new Map();
    const readFirst = new Set();
    parts.forEach((side, p) => {
        const set = new Set();
        side.forEach((line, k) => {
            readsOf(line).filter((reg) => !set.has(reg)).forEach((reg) => readFirst.add(reg));
            for (const reg of setsOf(line)) {
                counts.set(reg, (counts.get(reg) ?? 0) + 1);
                set.add(reg);
                if (!first.has(reg)) {
                    first.set(reg, [p, k]);
                }
            }
        });
    });
    const firsts = parts.map(() => new Map());
    for (const [reg, [p, k]] of first) {
        const instruction = parts[p][k].replace(GUARD, "$3");
        if (counts.get(reg) === (setters.get(reg) ?? 1) && !readFirst.has(reg) && setsOf(instruction).length === 1 && PURE.test(instruction)) {
            firsts[p].set(k, instruction);
        }
    }
    return firsts;
}

/**
 * The lines of `side` under predicate `pred` (negated or not), as the instructions of the block
 * that branched to it; `setters` counts the setters of each register of the kernel (settersOf()),
 * `firsts` the side's first setters that run unguarded (firstSetters(), of this side and the other
 * of an if and its else).
 */
export function guarded(w, side, pred, negated, setters, firsts = firstSetters([side], setters)[0]) {
    const lines = [];
    const once = (reg) => (setters.get(reg) ?? 1) === 1;
    // An inner predicate ("!%p13") -> that of both, until the inner one is set again.
    const both = new Map();
    for (const [k, line] of side.entries()) {
        const inner = GUARD.exec(line);
        const sets = setsOf(line);
        const load = inner === null ? GLOBAL_LOAD.exec(line) : null;
        if (sets.length === 1 && once(sets[0]) && pure(line)) {
            lines.push(line);
        } else if (firsts.has(k)) {
            lines.push(firsts.get(k));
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
