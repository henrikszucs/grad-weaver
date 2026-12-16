// The FFI of each runtime, behind one interface for the native GPU backends' drivers ("vulkan",
// "cuda"): Node's node:ffi (Node 26.9 and later, where it needs no flag), Deno's Deno.dlopen (with
// --allow-ffi) and Bun's bun:ffi. Each opens a library with signatures as node:ffi writes them
// ({ name: { arguments: [types], return: type } } of "uint64", "pointer", "uint32", "int32",
// "void") and gives { functions, pointerOf, memoryAt }: the functions take handles as bigints and
// pointers as typed arrays, addresses (bigints) or null, and return 64-bit values as bigints,
// whatever the runtime takes and gives; pointerOf(view) is a typed array's address, a bigint;
// memoryAt(address, byteLength) an ArrayBuffer over memory that the library mapped or allocated. Node's functions are its own, called
// directly; Deno's and Bun's are wrapped, to convert what they take. Each is reached through
// process.getBuiltinModule() or Deno's global, which neither a bundler nor a browser sees.

function builtin(name) {
    try {
        return globalThis.process?.getBuiltinModule?.(name) ?? null;
    } catch {
        return null;
    }
}

// Node's types, which functions.js writes, as Deno's and Bun's: a pointer as a pointer-sized
// integer on Deno (whose pointer type takes only its own pointer objects), Bun's own on Bun.
const DENO = { "uint64": "u64", "pointer": "usize", "uint32": "u32", "int32": "i32", "void": "void" };
const BUN = { "uint64": "u64", "pointer": "ptr", "uint32": "u32", "int32": "i32", "void": "void" };

// Functions that convert their arguments with `argument(value, type)` before `call`, and return
// a 64-bit result as a bigint.
function wrapped(symbols, signatures, argument) {
    return Object.fromEntries(Object.entries(signatures).map(([name, { "arguments": types, "return": result }]) => {
        const call = symbols[name];
        const wide = result === "uint64";
        return [name, (...values) => {
            const returned = call(...values.map((value, index) => argument(value, types[index])));
            return wide ? BigInt(returned) : returned;
        }];
    }));
}

function openNode(ffi, library, signatures) {
    const { functions } = ffi.dlopen(library, signatures);
    return { functions, "pointerOf": (view) => ffi.getRawPointer(view), "memoryAt": (address, byteLength) => ffi.toArrayBuffer(address, byteLength, false) };
}

function openDeno(deno, library, signatures) {
    const declared = Object.fromEntries(Object.entries(signatures).map(([name, signature]) => [name, { "parameters": signature.arguments.map((type) => DENO[type]), "result": DENO[signature.return] }]));
    const { symbols } = deno.dlopen(library, declared);
    const pointerOf = (view) => BigInt(deno.UnsafePointer.value(deno.UnsafePointer.of(view)) ?? 0);
    const argument = (value, type) => (type !== "pointer" ? value : (value === null ? 0n : (ArrayBuffer.isView(value) ? pointerOf(value) : value)));
    return {
        "functions": wrapped(symbols, signatures, argument),
        pointerOf,
        "memoryAt": (address, byteLength) => deno.UnsafePointerView.getArrayBuffer(deno.UnsafePointer.create(address), byteLength)
    };
}

function openBun(ffi, library, signatures) {
    const declared = Object.fromEntries(Object.entries(signatures).map(([name, signature]) => [name, { "args": signature.arguments.map((type) => BUN[type]), "returns": BUN[signature.return] }]));
    const { symbols } = ffi.dlopen(library, declared);
    // Bun takes an address as a number (addresses are below 2^53), a typed array as it is.
    const argument = (value, type) => (type === "pointer" && typeof value === "bigint" ? Number(value) : value);
    return {
        "functions": wrapped(symbols, signatures, argument),
        "pointerOf": (view) => BigInt(ffi.ptr(view)),
        "memoryAt": (address, byteLength) => ffi.toArrayBuffer(Number(address), 0, byteLength)
    };
}

/**
 * The runtime's FFI: { name, open(library, signatures) }, open() throwing where the library
 * cannot be opened; { name, missing } where the runtime has one it may not use (why); or null
 * where it has none.
 */
export function runtimeFfi() {
    const node = builtin("node:ffi");
    if (typeof node?.dlopen === "function") {
        return { "name": "node:ffi", "open": (library, signatures) => openNode(node, library, signatures) };
    }
    const deno = globalThis.Deno;
    if (typeof deno?.dlopen === "function") {
        // Asked without a prompt, which Deno would show for an FFI it was not allowed, and which
        // "auto", asking every backend, must not bring up.
        if (deno.permissions?.querySync?.({ "name": "ffi" }).state !== "granted") {
            return { "name": "Deno's FFI", "missing": "it needs Deno's FFI, which takes --allow-ffi (or --allow-all)" };
        }
        return { "name": "Deno's FFI", "open": (library, signatures) => openDeno(deno, library, signatures) };
    }
    const bun = globalThis.Bun === undefined ? null : builtin("bun:ffi");
    if (typeof bun?.dlopen === "function") {
        return { "name": "bun:ffi", "open": (library, signatures) => openBun(bun, library, signatures) };
    }
    return null;
}
