// A WGSL module being compiled (index.js): what its functions see beyond their own names. Its
// constants, folded; its private and workgroup variables; its storage buffers (arrays, or one
// value each), each reached by the address that a kernel's push constants hold at the buffer's
// binding (8 bytes each, in the order of the bindings); the built-ins its entry point takes; and its functions, each compiled
// once it is called (so a helper that nothing calls adds nothing, not even its capabilities).

import { BuiltIn, Decoration, Op, StorageClass } from "../spirv/enums.js";
import { instruction } from "../spirv/module.js";
import { constantId, FunctionBuilder, typeOf, valueOf } from "./builder.js";
import { storageBase } from "./access.js";
import { convertConstant } from "./constants.js";
import { evaluate, typeIn } from "./evaluate.js";
import { WgslError } from "./lexer.js";
import { statements } from "./statements.js";
import { alignmentOf, array, concrete, scalar } from "./types.js";

const BUILTINS = {
    "global_invocation_id": BuiltIn.GlobalInvocationId, "local_invocation_id": BuiltIn.LocalInvocationId,
    "local_invocation_index": BuiltIn.LocalInvocationIndex, "workgroup_id": BuiltIn.WorkgroupId, "num_workgroups": BuiltIn.NumWorkgroups
};

// Instead of a function's builder where only constants may be calculated: a module's constants.
const CONSTANTS_ONLY = new Proxy({}, {
    get() {
        throw new WgslError("A constant of the module must be calculated from constants.");
    }
});

export class Program {
    m;
    target;
    // The scalar types used, for the capabilities.
    used = new Set();
    // Global variables, for the entry point's interface.
    interfaces = [];
    #names = new Map();
    #functions = new Map();
    #declared = new Map();
    #queue = [];
    #glsl = null;
    #pushConstants = null;
    #bindings = 0;

    constructor(m, target, declarations) {
        this.m = m;
        this.target = target;
        for (const declaration of declarations) {
            if (declaration.kind === "fn") {
                this.#functions.set(declaration.name, declaration);
            } else if (declaration.kind === "var" && declaration.space === "storage") {
                this.#bindings = Math.max(this.#bindings, this.#bindingOf(declaration) + 1);
            }
        }
        const context = { "module": this, "f": CONSTANTS_ONLY, "scopes": [], "targets": [] };
        for (const declaration of declarations) {
            if (declaration.kind === "const") {
                const value = valueOf(context, evaluate(context, declaration.init));
                this.#names.set(declaration.name, declaration.type === null ? value : convertConstant(value, typeIn(context, declaration.type)));
            } else if (declaration.kind === "var") {
                this.#names.set(declaration.name, this.#variable(context, declaration));
            }
        }
    }

    // The id of GLSL.std.450's import.
    glsl() {
        this.#glsl ??= this.m.importSet("GLSL.std.450");
        return this.#glsl;
    }

    // The value of a name of the module in a function's context, or undefined.
    global(context, name) {
        const found = this.#names.get(name);
        if (found?.binding === undefined) {
            return found;
        }
        // A storage buffer: its address read once in each function, in its preamble.
        const key = `binding ${found.binding}`;
        if (!context.bases.has(key)) {
            const u64 = typeOf(context, scalar("u64"));
            const member = context.f.early(Op.AccessChain, this.m.pointerType(StorageClass.PushConstant, u64), this.#pushConstantsVariable(), this.m.constant(typeOf(context, scalar("u32")), found.binding));
            const address = context.f.early(Op.Load, u64, member);
            context.bases.set(key, storageBase(context, found.element, address));
        }
        if (found.single) {
            // One value, not an array: the address is its own.
            return { "type": found.element, "reference": true, "storageClass": StorageClass.PhysicalStorageBuffer, "pointer": context.bases.get(key), "align": alignmentOf(found.element) };
        }
        return { "type": array(found.element, null), "reference": true, "storageClass": StorageClass.PhysicalStorageBuffer, "base": context.bases.get(key) };
    }

    functionNamed(name) {
        return this.#functions.get(name);
    }

    // A function's id, parameters' and return types: compiled later where it is new.
    declared(fn) {
        if (!this.#declared.has(fn)) {
            const context = { "module": this, "f": CONSTANTS_ONLY, "scopes": [], "targets": [] };
            const params = fn.params.map((param) => typeIn(context, param.type));
            const returns = fn.returns === null ? null : typeIn(context, fn.returns);
            this.#declared.set(fn, { "id": this.m.id(), params, returns });
            this.#queue.push(fn);
        }
        return this.#declared.get(fn);
    }

    /** Compiles the entry point `main` and every function it calls: the entry point's id. */
    compileFunctions(entry) {
        const { id } = this.declared(entry);
        while (this.#queue.length > 0) {
            this.#compile(this.#queue.shift());
        }
        return id;
    }

    // The bytes of push constants the kernel takes: 8 for each binding.
    get pushBytes() {
        return this.#bindings * 8;
    }

    #compile(fn) {
        const { id, params, returns } = this.declared(fn);
        const f = new FunctionBuilder(this.m);
        const context = { "module": this, f, "scopes": [new Map()], "targets": [], "returnType": returns, "bases": new Map() };
        const voidType = this.m.voidType();
        const returnType = returns === null ? voidType : typeOf(context, returns);
        // The entry point's built-ins are inputs, not parameters.
        const passed = params.filter((_, k) => fn.params[k].attributes.builtin === undefined);
        const head = [...instruction(Op.Function, [returnType, id, 0, this.m.functionType(returnType, ...passed.map((type) => typeOf(context, type)))])];
        fn.params.forEach((param, k) => {
            if (param.attributes.builtin !== undefined) {
                context.scopes[0].set(param.name, this.#builtin(context, param.attributes.builtin[0].name, params[k]));
                return;
            }
            const paramId = this.m.id();
            head.push(...instruction(Op.FunctionParameter, [typeOf(context, params[k]), paramId]));
            context.scopes[0].set(param.name, { "type": params[k], "id": paramId });
        });
        statements(context, fn.body, false);
        if (!f.terminated) {
            if (returns === null) {
                f.terminate(Op.Return);
            } else {
                f.terminate(Op.Unreachable);
            }
        }
        this.m.appendFunction(f.words(head));
    }

    // A built-in input of the entry point, read in its preamble.
    #builtin(context, name, type) {
        if (!Object.hasOwn(BUILTINS, name)) {
            throw new WgslError(`Unknown built-in ${name}.`);
        }
        const variable = this.m.variable(this.m.pointerType(StorageClass.Input, typeOf(context, type)), StorageClass.Input);
        this.m.decorate(variable, Decoration.BuiltIn, BUILTINS[name]);
        this.interfaces.push(variable);
        return { type, "id": context.f.early(Op.Load, typeOf(context, type), variable) };
    }

    #bindingOf(declaration) {
        const binding = declaration.attributes.binding?.[0];
        if (binding === undefined || binding.kind !== "literal") {
            throw new WgslError(`The storage buffer ${declaration.name} needs a @binding.`, declaration.line);
        }
        return Number(binding.value);
    }

    // A variable of the module: a storage buffer (its element type and binding), or a private or
    // workgroup one (a reference).
    #variable(context, declaration) {
        // The declared type, or the initializer's (var<private> drawn = vec2u(0u)).
        const initial = declaration.init === null ? null : valueOf(context, evaluate(context, declaration.init));
        if (declaration.type === null && initial === null) {
            throw new WgslError(`The variable ${declaration.name} needs a type or an initializer.`, declaration.line);
        }
        const type = declaration.type === null ? concrete(initial.type) : typeIn(context, declaration.type);
        if (declaration.space === "storage") {
            // An array of a length known at run time, or one value (a vec4u of constants).
            const runtime = type.kind === "array" && type.count === null;
            return { "binding": this.#bindingOf(declaration), "element": runtime ? type.element : type, "single": !runtime };
        }
        const storageClass = { "private": StorageClass.Private, "workgroup": StorageClass.Workgroup }[declaration.space];
        if (storageClass === undefined) {
            throw new WgslError(`Variables of the ${declaration.space} address space are not compiled.`, declaration.line);
        }
        let initializer;
        if (initial !== null) {
            if (initial.constant === undefined) {
                throw new WgslError(`The initializer of ${declaration.name} must be a constant.`, declaration.line);
            }
            initializer = constantId(context, initial.type === type ? initial : convertConstant(initial, type));
        } else if (storageClass === StorageClass.Private) {
            initializer = this.m.nullConstant(typeOf(context, type));
        }
        const pointer = this.m.variable(this.m.pointerType(storageClass, typeOf(context, type)), storageClass, initializer);
        this.interfaces.push(pointer);
        return { type, "reference": true, pointer, storageClass };
    }

    // The push constants: an address (u64) for each binding.
    #pushConstantsVariable() {
        if (this.#pushConstants === null) {
            const u64 = this.m.intType(64, false);
            this.used.add("u64");
            const block = this.m.structType(Array(this.#bindings).fill(u64), { "offsets": Array.from({ "length": this.#bindings }, (_, k) => 8 * k), "block": true });
            this.#pushConstants = this.m.variable(this.m.pointerType(StorageClass.PushConstant, block), StorageClass.PushConstant);
            this.interfaces.push(this.#pushConstants);
        }
        return this.#pushConstants;
    }
}
