// Assembles a parsed "(module ...)" into its binary: functions, at most one memory import,
// "(import "module" "name" (memory MIN MAX? shared?))", and function imports, "(import "module"
// "name" (func $name? (param ...)* (result T)?))", in any order. Imported functions come first in
// the functions' numbering, as WebAssembly has it. It writes the sections type (function types,
// each once), import, function, export (the functions' inline exports, in the order of the text)
// and code, and leaves out the ones that would be empty.

import { SECTIONS, name, section, unsigned, vector } from "./encode.js";
import { assembleFunction, readFunction } from "./functions.js";
import { position } from "./parse.js";
import { readUnsigned } from "./numbers.js";

const HEADER = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

// The kind bytes of an imported function and memory, and of an exported function.
const FUNCTION_IMPORT = 0x00;
const MEMORY_IMPORT = 0x02;
const FUNCTION_EXPORT = 0x00;

function fail(message, node) {
    throw new Error(`${message} (${position(node)})`);
}

// The import of a memory: its entry in the import section.
function readMemoryImport(node) {
    const [, module, field, memory] = node.list;
    if (module?.string === undefined || field?.string === undefined || memory?.list?.[0]?.atom !== "memory" || node.list.length !== 4) {
        fail("Expected \"(import \"module\" \"name\" (memory MIN MAX? shared?))\"", node);
    }
    const limits = memory.list.slice(1).map((item) => item.atom);
    const shared = limits.at(-1) === "shared";
    const sizes = (shared ? limits.slice(0, -1) : limits).map((text) => readUnsigned(text ?? ""));
    if (sizes.length < 1 || sizes.length > 2 || sizes.includes(undefined)) {
        fail("Expected the limits of a memory, \"MIN MAX? shared?\"", memory);
    }
    if (shared && sizes.length < 2) {
        fail("A shared memory needs a maximum size", memory);
    }
    const flags = shared ? 0x03 : sizes.length - 1;
    return [...name(module.string), ...name(field.string), MEMORY_IMPORT, flags, ...sizes.flatMap(unsigned)];
}

// The bytes of the module in `tree`, the result of parse().
export function assembleModule(tree) {
    const module = tree[0];
    if (tree.length !== 1 || module.list?.[0]?.atom !== "module") {
        fail("Expected one \"(module ...)\"", module ?? { "line": 1, "column": 1 });
    }
    // The imports in the order of the text: a memory's entry, or { function } (its index).
    const imports = [];
    // Imported functions, { module, field, header }: a header as readFunction() reads it.
    const imported = [];
    const functions = [];
    for (const field of module.list.slice(1)) {
        const kind = field.list?.[0]?.atom;
        if (kind === "import" && field.list[3]?.list?.[0]?.atom === "func") {
            const [, module, name, signature] = field.list;
            if (module.string === undefined || name.string === undefined || field.list.length !== 4) {
                fail("Expected \"(import \"module\" \"name\" (func $name? (param ...)* (result T)?))\"", field);
            }
            const header = readFunction(signature, imported.length);
            if (header.exports.length > 0 || header.locals.length > 0 || header.body.length > 0) {
                fail("An imported function has only params and a result", signature);
            }
            imports.push({ "function": imported.length });
            imported.push({ "module": module.string, "field": name.string, header });
        } else if (kind === "import") {
            if (imports.some((entry) => Array.isArray(entry))) {
                fail("A module may import at most one memory", field);
            }
            imports.push(readMemoryImport(field));
        } else if (kind === "func") {
            functions.push(readFunction(field, functions.length));
        } else {
            fail(`Unexpected "${kind ?? field.atom ?? field.string}" in a module`, field);
        }
    }
    // Every function, the imported ones first, as the module numbers them.
    const all = [...imported.map(({ header }) => header), ...functions];
    const indices = new Map();
    all.forEach((header, index) => {
        if (header.name !== null) {
            if (indices.has(header.name)) {
                throw new Error(`Duplicate function ${header.name}`);
            }
            indices.set(header.name, index);
        }
    });
    // Function types, each written once, in the order they first appear.
    const types = new Map();
    const typeIndices = all.map((header) => {
        const type = [0x60, ...vector(header.params.map((type) => [type])), ...vector(header.results.map((type) => [type]))];
        const key = type.join(",");
        if (!types.has(key)) {
            types.set(key, { "index": types.size, type });
        }
        return types.get(key).index;
    });
    const exports = functions.flatMap((header, index) => header.exports.map((text) => [...name(text), FUNCTION_EXPORT, ...unsigned(imported.length + index)]));
    const importEntries = imports.map((entry) => {
        if (Array.isArray(entry)) {
            return entry;
        }
        const { module, field } = imported[entry.function];
        return [...name(module), ...name(field), FUNCTION_IMPORT, ...unsigned(typeIndices[entry.function])];
    });
    const sections = [
        [SECTIONS.type, [...types.values()].map(({ type }) => type)],
        [SECTIONS.import, importEntries],
        [SECTIONS.function, typeIndices.slice(imported.length).map(unsigned)],
        [SECTIONS.export, exports],
        [SECTIONS.code, functions.map((header) => assembleFunction(header, indices, all.length))]
    ];
    return new Uint8Array([
        ...HEADER,
        ...sections.flatMap(([id, items]) => (items.length === 0 ? [] : section(id, vector(items))))
    ]);
}
