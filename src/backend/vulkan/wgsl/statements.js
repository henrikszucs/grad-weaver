// Statements in the WGSL compiler: declarations, assignments and calls, and control flow in the
// structured form SPIR-V asks for: an if is a selection with its merge block; a loop (loop, for,
// while) a header with its merge and continue blocks, its condition in a block of its own, its
// continuing (or a for's update) in the continue block, which ends with `break if`'s branch or
// one back to the header; a switch a selection over its cases. A var is a variable of the
// function, written where it is declared (as WGSL initializes it each time, in a loop too); a
// let and a const bind a value.

import { LoopControl, Op, SelectionControl, StorageClass } from "../spirv/enums.js";
import { coerce, materialize, store, typeOf, valueOf } from "./builder.js";
import { convertConstant } from "./constants.js";
import { evaluate, typeIn } from "./evaluate.js";
import { WgslError } from "./lexer.js";
import { binary } from "./operators.js";
import { BOOL, concrete, I32, isInteger } from "./types.js";

/** The statements of a body, in a scope of their own unless `scoped` is false. */
export function statements(context, body, scoped = true) {
    if (scoped) {
        context.scopes.push(new Map());
    }
    for (const statement of body) {
        try {
            run(context, statement);
        } catch (error) {
            if (error instanceof WgslError && !/\(line \d+\)$/.test(error.message) && statement.line !== undefined) {
                error.message = `${error.message} (line ${statement.line})`;
            }
            throw error;
        }
    }
    if (scoped) {
        context.scopes.pop();
    }
}

const bind = (context, name, value) => context.scopes.at(-1).set(name, value);

function run(context, statement) {
    const { f } = context;
    switch (statement.kind) {
        case "let":
        case "const": {
            let value = valueOf(context, evaluate(context, statement.init));
            if (statement.type !== null) {
                value = coerce(context, value, typeIn(context, statement.type));
            } else if (statement.kind === "let" && value.constant !== undefined) {
                value = convertConstant(value, concrete(value.type));
            }
            if (statement.kind === "const" && value.constant === undefined) {
                throw new WgslError(`const ${statement.name} is not a constant.`);
            }
            bind(context, statement.name, value);
            return;
        }
        case "var": {
            const init = statement.init === null ? null : evaluate(context, statement.init);
            const type = statement.type !== null ? typeIn(context, statement.type) : concrete(valueOf(context, init).type);
            const { m } = context.module;
            const pointer = f.variable(m.pointerType(StorageClass.Function, typeOf(context, type)));
            const reference = { type, "reference": true, pointer, "storageClass": StorageClass.Function };
            store(context, reference, init ?? { type, "id": m.nullConstant(typeOf(context, type)) });
            bind(context, statement.name, reference);
            return;
        }
        case "assign": {
            const target = evaluate(context, statement.target);
            if (!target.reference) {
                throw new WgslError("Only a variable or an element of one can be assigned.");
            }
            const value = evaluate(context, statement.value);
            store(context, target, statement.op === "=" ? value : binary(context, statement.op.slice(0, -1), target, value));
            return;
        }
        case "phony":
            // `_ = arrayLength(&buffer)` names a buffer for WebGPU's layout: nothing here.
            if (!(statement.value.kind === "call" && statement.value.name === "arrayLength")) {
                evaluate(context, statement.value);
            }
            return;
        case "call":
            evaluate(context, statement.call);
            return;
        case "block":
            statements(context, statement.body);
            return;
        case "if":
            runIf(context, statement);
            return;
        case "for":
            context.scopes.push(new Map());
            if (statement.init !== null) {
                run(context, statement.init);
            }
            loop(context, { "condition": statement.condition, "body": statement.body, "continuing": statement.update === null ? [] : [statement.update], "breakIf": null });
            context.scopes.pop();
            return;
        case "while":
            loop(context, { "condition": statement.condition, "body": statement.body, "continuing": [], "breakIf": null });
            return;
        case "loop":
            loop(context, { "condition": null, "body": statement.body, "continuing": statement.continuing ?? [], "breakIf": statement.breakIf });
            return;
        case "switch":
            runSwitch(context, statement);
            return;
        case "break":
            f.branch(innermost(context, () => true).merge);
            return;
        case "continue":
            f.branch(innermost(context, (target) => target.loop).continue);
            return;
        case "return":
            if (statement.value === null) {
                f.terminate(Op.Return);
            } else {
                f.terminate(Op.ReturnValue, materialize(context, coerce(context, evaluate(context, statement.value), context.returnType)));
            }
            return;
        default:
            throw new WgslError(`Unknown statement ${statement.kind}.`);
    }
}

// The innermost loop or switch that `accepts`: its { merge, continue, loop }.
function innermost(context, accepts) {
    const target = context.targets.findLast(accepts);
    if (target === undefined) {
        throw new WgslError("break or continue outside a loop.");
    }
    return target;
}

const condition = (context, expression) => materialize(context, coerce(context, evaluate(context, expression), BOOL));

function runIf(context, { condition: test, then, otherwise }) {
    const { f, module: { m } } = context;
    const c = condition(context, test);
    const thenBlock = m.id();
    const merge = m.id();
    const elseBlock = otherwise === null ? merge : m.id();
    f.emit(Op.SelectionMerge, merge, SelectionControl.None);
    f.terminate(Op.BranchConditional, c, thenBlock, elseBlock);
    f.block(thenBlock);
    statements(context, then);
    f.branch(merge);
    if (otherwise !== null) {
        f.block(elseBlock);
        statements(context, otherwise);
        f.branch(merge);
    }
    f.block(merge);
}

// A loop: its condition checked before each turn (for, while), its body, then its continuing.
// The body's names are seen in the continuing, as WGSL has it.
function loop(context, { condition: test, body, continuing, breakIf }) {
    const { f, module: { m } } = context;
    const header = m.id();
    const bodyBlock = m.id();
    const continueBlock = m.id();
    const merge = m.id();
    f.branch(header);
    f.block(header);
    f.emit(Op.LoopMerge, merge, continueBlock, LoopControl.None);
    if (test === null) {
        f.terminate(Op.Branch, bodyBlock);
    } else {
        const check = m.id();
        f.terminate(Op.Branch, check);
        f.block(check);
        f.terminate(Op.BranchConditional, condition(context, test), bodyBlock, merge);
    }
    f.block(bodyBlock);
    context.targets.push({ merge, "continue": continueBlock, "loop": true });
    context.scopes.push(new Map());
    statements(context, body, false);
    f.branch(continueBlock);
    f.block(continueBlock);
    context.targets.pop();
    statements(context, continuing, false);
    context.scopes.pop();
    if (breakIf === null) {
        f.terminate(Op.Branch, header);
    } else {
        f.terminate(Op.BranchConditional, condition(context, breakIf), merge, header);
    }
    f.block(merge);
}

// switch selector { case ...: { } default: { } }: break leaves it.
function runSwitch(context, { selector, clauses }) {
    const { f, module: { m } } = context;
    const read = valueOf(context, evaluate(context, selector));
    if (!isInteger(read.type)) {
        throw new WgslError("A switch selects by an integer.");
    }
    const type = concrete(read.type);
    const value = materialize(context, read);
    const merge = m.id();
    const labels = clauses.map(() => m.id());
    let otherwise = merge;
    const cases = [];
    clauses.forEach((clause, k) => clause.selectors.forEach((each) => {
        if (each === null) {
            otherwise = labels[k];
        } else {
            const constant = valueOf(context, evaluate(context, each));
            const word = Number(convertConstant(constant, type === I32 ? I32 : type).constant);
            cases.push(word >>> 0, labels[k]);
        }
    }));
    f.emit(Op.SelectionMerge, merge, SelectionControl.None);
    f.terminate(Op.Switch, value, otherwise, ...cases);
    context.targets.push({ merge, "loop": false });
    clauses.forEach((clause, k) => {
        f.block(labels[k]);
        statements(context, clause.body);
        f.branch(merge);
    });
    context.targets.pop();
    f.block(merge);
}
