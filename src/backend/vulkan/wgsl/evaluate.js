// Expressions in the WGSL compiler: a tree (expressions.js) to a value (builder.js), with the
// names in scope (a function's, then the module's), calls of functions, built-ins and
// constructors, and && and || kept short where their right side could read memory or call a
// function (a guard of an index, as `i < n && a[i] > 0`): it is evaluated only where it
// decides, through a branch and a phi.

import { Op, SelectionControl } from "../spirv/enums.js";
import { coerce, materialize, typeOf, valueOf } from "./builder.js";
import { bitcast, construct } from "./conversions.js";
import { callMatrix, elementwiseMatrix, MATRIX_BUILTINS, rowReduceMatrix } from "./matrices.js";
import { index, member } from "./access.js";
import { callBuiltin, isBuiltin } from "./builtins.js";
import { abstractOf } from "./constants.js";
import { WgslError } from "./lexer.js";
import { binary, unary } from "./operators.js";
import { BOOL, namesType, resolveType, scalar } from "./types.js";

/** The binding of a name: a function's scopes, innermost first, then the module's. */
export function lookup(context, name, line) {
    for (let k = context.scopes.length - 1; k >= 0; k--) {
        if (context.scopes[k].has(name)) {
            return context.scopes[k].get(name);
        }
    }
    const global = context.module.global(context, name);
    if (global === undefined) {
        throw new WgslError(`Unknown name ${name}.`, line);
    }
    return global;
}

/** A type tree resolved, array lengths from constant expressions. */
export function typeIn(context, tree) {
    return resolveType(tree, (expression) => {
        const value = valueOf(context, evaluate(context, expression));
        if (value.constant === undefined) {
            throw new WgslError("An array's length must be a constant.", expression.line);
        }
        return value.constant;
    });
}

/** The value of an expression. */
export function evaluate(context, expression) {
    try {
        return evaluateKind(context, expression);
    } catch (error) {
        if (error instanceof WgslError && !/\(line \d+\)$/.test(error.message) && expression.line !== undefined) {
            error.message = `${error.message} (line ${expression.line})`;
        }
        throw error;
    }
}

function evaluateKind(context, expression) {
    switch (expression.kind) {
        case "literal":
            return { "type": expression.type.startsWith("abstract") ? abstractOf(expression.value) : scalar(expression.type), "constant": expression.value };
        case "identifier": {
            const found = lookup(context, expression.name, expression.line);
            if (found.type === undefined) {
                throw new WgslError(`${expression.name} is not a value.`, expression.line);
            }
            return found;
        }
        case "unary":
            return unary(context, expression.op, evaluate(context, expression.operand));
        case "binary":
            if ((expression.op === "&&" || expression.op === "||") && mayTouch(expression.right)) {
                return shortCircuit(context, expression);
            }
            return binary(context, expression.op, evaluate(context, expression.left), evaluate(context, expression.right));
        case "index":
            return index(context, evaluate(context, expression.base), evaluate(context, expression.index));
        case "member":
            return member(context, evaluate(context, expression.base), expression.name);
        case "call":
            return call(context, expression);
        default:
            throw new WgslError(`Unknown expression ${expression.kind}.`, expression.line);
    }
}

// True if evaluating an expression could read memory past a guard or call a function.
function mayTouch(expression) {
    switch (expression.kind) {
        case "index":
            return true;
        case "call":
            return !namesType(expression.name) || expression.args.some(mayTouch);
        case "unary":
            return mayTouch(expression.operand);
        case "binary":
            return mayTouch(expression.left) || mayTouch(expression.right);
        case "member":
            return mayTouch(expression.base);
        default:
            return false;
    }
}

// a && b, or a || b, with b evaluated only where a does not decide.
function shortCircuit(context, { op, left, right }) {
    const { f, module } = context;
    const a = materialize(context, coerce(context, evaluate(context, left), BOOL));
    const start = f.label;
    const rightBlock = module.m.id();
    const merge = module.m.id();
    f.emit(Op.SelectionMerge, merge, SelectionControl.None);
    f.terminate(Op.BranchConditional, a, ...(op === "&&" ? [rightBlock, merge] : [merge, rightBlock]));
    f.block(rightBlock);
    const b = materialize(context, coerce(context, evaluate(context, right), BOOL));
    const end = f.label;
    f.branch(merge);
    f.block(merge);
    const decided = module.m.constant(typeOf(context, BOOL), op === "||");
    return { "type": BOOL, "id": f.result(Op.Phi, typeOf(context, BOOL), decided, start, b, end) };
}

// A call: bitcast, a constructor, a function of the module, or a built-in.
function call(context, { name, template, args, line }) {
    if (name === "bitcast") {
        return bitcast(context, typeIn(context, template[0]), evaluate(context, args[0]));
    }
    if (name === "subgroupMatrixElementwise") {
        return elementwiseMatrix(context, args, (tree) => evaluate(context, tree));
    }
    if (name === "subgroupMatrixRowReduce") {
        return rowReduceMatrix(context, args, (tree) => evaluate(context, tree));
    }
    if (MATRIX_BUILTINS.has(name)) {
        return callMatrix(context, name, template, args.map((arg) => evaluate(context, arg)), (tree) => typeIn(context, tree));
    }
    if (namesType(name)) {
        return construct(context, typeIn(context, { name, template, line }), args.map((arg) => evaluate(context, arg)));
    }
    const fn = context.module.functionNamed(name);
    if (fn !== undefined) {
        return callFunction(context, fn, args.map((arg) => evaluate(context, arg)), line);
    }
    if (isBuiltin(name)) {
        return callBuiltin(context, name, args.map((arg) => evaluate(context, arg)));
    }
    throw new WgslError(`Unknown function ${name}.`, line);
}

// A call of a function of the module: its arguments as its parameters' types.
function callFunction(context, fn, args, line) {
    const { params, returns, id } = context.module.declared(fn);
    if (args.length !== params.length) {
        throw new WgslError(`${fn.name}() takes ${params.length} arguments, not ${args.length}.`, line);
    }
    const ids = args.map((arg, k) => materialize(context, coerce(context, arg, params[k])));
    const resultType = returns === null ? context.module.m.voidType() : typeOf(context, returns);
    const result = context.f.result(Op.FunctionCall, resultType, id, ...ids);
    return returns === null ? { "type": null } : { "type": returns, "id": result };
}
