// Vulkan structures in memory: the layouts of structures.js (each member's offset, and the size,
// by C's rules on 64-bit platforms), and Structure, one or several of a structure in memory of
// their own, whose members are set and read by name; a member of a member by a dotted path
// ("properties.limits.maxPushConstantsSize").

import { STRUCTURES } from "./structures.js";

// The scalar types: [size, alignment].
const SCALARS = { "u8": [1, 1], "u32": [4, 4], "i32": [4, 4], "f32": [4, 4], "u64": [8, 8], "ptr": [8, 8] };

const roundUp = (value, alignment) => Math.ceil(value / alignment) * alignment;

const layouts = new Map();

/**
 * The layout of a structure of structures.js: { name, sType, size, align, members }, members a
 * Map from a name to { type, offset, count, size, layout } (size: of one element; layout: of a
 * member that is a structure, else null).
 */
export function layoutOf(name) {
    if (!layouts.has(name)) {
        layouts.set(name, computeLayout(name));
    }
    return layouts.get(name);
}

function computeLayout(name) {
    if (!Object.hasOwn(STRUCTURES, name)) {
        throw new Error(`The "vulkan" backend has no layout of ${name} (driver/structures.js).`);
    }
    const [sType, text] = STRUCTURES[name];
    const declarations = [...(sType === null ? [] : ["u32 sType", "ptr pNext"]), ...text.split(",").map((declaration) => declaration.trim())];
    const members = new Map();
    let offset = 0;
    let align = 1;
    for (const declaration of declarations) {
        const parts = /^(\w+) (\w+)(?:\[(\d+)\])?$/.exec(declaration);
        if (parts === null) {
            throw new Error(`${name}: "${declaration}" is not a member (driver/structures.js).`);
        }
        const [, type, member, count = "1"] = parts;
        const layout = Object.hasOwn(SCALARS, type) ? null : layoutOf(type);
        const [size, alignment] = layout ? [layout.size, layout.align] : SCALARS[type];
        offset = roundUp(offset, alignment);
        members.set(member, Object.freeze({ type, offset, "count": Number(count), size, layout }));
        offset += size * Number(count);
        align = Math.max(align, alignment);
    }
    return Object.freeze({ name, sType, "size": roundUp(offset, align), align, members });
}

/**
 * The member of a layout at a dotted path, with its offset from the structure's start; an element
 * of an array of structures by its index ("memoryTypes[2].heapIndex").
 */
export function memberOf(layout, path) {
    let found = null;
    let base = 0;
    let current = layout;
    for (const part of path.split(".")) {
        const [, name, index = "0"] = /^(\w+)(?:\[(\d+)\])?$/.exec(part) ?? [];
        const member = current?.members.get(name);
        if (!member || Number(index) >= member.count) {
            throw new Error(`${layout.name} has no member ${path} (driver/structures.js).`);
        }
        found = member;
        base += member.offset + Number(index) * member.size;
        current = member.layout;
    }
    return { ...found, "offset": base };
}

const READERS = {
    "u8": (view, at) => view.getUint8(at),
    "u32": (view, at) => view.getUint32(at, true),
    "i32": (view, at) => view.getInt32(at, true),
    "f32": (view, at) => view.getFloat32(at, true),
    "u64": (view, at) => view.getBigUint64(at, true),
    "ptr": (view, at) => view.getBigUint64(at, true)
};

/**
 * One structure, or an array of `count` of them, in memory of its own (an ArrayBuffer, which the
 * garbage collector does not move), passed to Vulkan by `bytes` or `address`. A pointer member
 * takes another Structure, a typed array, an address (a bigint) or null; what it points to is kept
 * as long as this structure is.
 */
export class Structure {
    layout;
    bytes;
    #view;
    #pointerOf;
    // What pointer members point to, kept from the garbage collector.
    #kept = [];

    /**
     * - name:      of the structure (structures.js)
     * - pointerOf: the address of a typed array (the runtime's FFI, runtime.js)
     * - values:    members to set, by path, in each element; sType is set where it has one
     */
    constructor(name, pointerOf, values = {}, count = 1) {
        this.layout = layoutOf(name);
        this.bytes = new Uint8Array(new ArrayBuffer(this.layout.size * count));
        this.#view = new DataView(this.bytes.buffer);
        this.#pointerOf = pointerOf;
        for (let index = 0; index < count; index++) {
            this.#setTypes(this.layout, index * this.layout.size);
            for (const [path, value] of Object.entries(values)) {
                this.set(path, value, index);
            }
        }
    }

    get address() {
        return this.#pointerOf(this.bytes);
    }

    // Sets a member of element `index`; an array member takes an array of values.
    set(path, value, index = 0) {
        const member = memberOf(this.layout, path);
        const at = index * this.layout.size + member.offset;
        const values = member.count > 1 ? value : [value];
        values.forEach((each, element) => this.#write(member.type, at + element * member.size, each));
        return this;
    }

    // A member of element `index`: a number, or a bigint (u64, ptr); an array member's values as
    // an array.
    get(path, index = 0) {
        const member = memberOf(this.layout, path);
        const at = index * this.layout.size + member.offset;
        if (member.layout !== null) {
            throw new Error(`${this.layout.name}.${path} is a structure: read its members.`);
        }
        const values = Array.from({ "length": member.count }, (_, element) => READERS[member.type](this.#view, at + element * member.size));
        return member.count > 1 ? values : values[0];
    }

    // A member of chars (u8[n]) of element `index`, as the text before its first NUL.
    text(path, index = 0) {
        const member = memberOf(this.layout, path);
        const start = index * this.layout.size + member.offset;
        const chars = this.bytes.subarray(start, start + member.count);
        const end = chars.indexOf(0);
        return new TextDecoder().decode(end === -1 ? chars : chars.subarray(0, end));
    }

    // The sType of a structure at `at`, and of each structure member in it.
    #setTypes(layout, at) {
        if (layout.sType !== null) {
            this.#view.setUint32(at, layout.sType, true);
        }
        for (const member of layout.members.values()) {
            for (let element = 0; member.layout !== null && element < member.count; element++) {
                this.#setTypes(member.layout, at + member.offset + element * member.size);
            }
        }
    }

    #write(type, at, value) {
        switch (type) {
            case "u8":
                this.#view.setUint8(at, value);
                break;
            case "u32":
                this.#view.setUint32(at, value, true);
                break;
            case "i32":
                this.#view.setInt32(at, value, true);
                break;
            case "f32":
                this.#view.setFloat32(at, value, true);
                break;
            case "u64":
                this.#view.setBigUint64(at, BigInt(value), true);
                break;
            case "ptr":
                this.#view.setBigUint64(at, this.#addressOf(value), true);
                break;
            default:
                throw new Error(`${this.layout.name}: a structure member is set by its own members.`);
        }
    }

    #addressOf(value) {
        if (value === null || value === undefined) {
            return 0n;
        }
        if (typeof value === "bigint") {
            return value;
        }
        this.#kept.push(value);
        return value instanceof Structure ? value.address : this.#pointerOf(value);
    }
}

/**
 * A typed array of `Type` holding `values`, in an ArrayBuffer of its own: what a pointer is given
 * (a small typed array made otherwise may live in the garbage collector's heap, which moves it).
 */
export function owned(Type, values) {
    const array = new Type(new ArrayBuffer(values.length * Type.BYTES_PER_ELEMENT));
    array.set(values);
    return array;
}

/** A string as C takes it: its UTF-8 bytes and a NUL, in memory of their own. */
export function cString(text) {
    const encoded = new TextEncoder().encode(text);
    const bytes = new Uint8Array(new ArrayBuffer(encoded.length + 1));
    bytes.set(encoded);
    return bytes;
}
