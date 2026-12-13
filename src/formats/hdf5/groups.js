// The members of an HDF5 group, name -> object header address: of an old-style group (what h5py
// writes by default) through its symbol table, a version 1 B-tree of symbol table nodes ("TREE",
// "SNOD") whose names are in a local heap ("HEAP"); of a new-style one (libver "latest") from its
// link messages. Links stored densely (in a fractal heap: a new-style group of many members) and
// soft and external links are refused or passed over by name.

import { Cursor, damagedHdf5 } from "./bytes.js";
import { MESSAGES } from "./headers.js";
import { denseLinksOf, linkOf, symbolTableOf } from "./messages.js";

// A local heap's data segment: the names of a symbol table.
async function localHeap(file, address) {
    const { sizes } = file;
    const head = new Cursor(await file.read(address, 8 + 2 * sizes.length + sizes.offset, "a local heap"), sizes);
    head.signature("HEAP", "a local heap");
    head.skip(4);
    const size = head.length();
    head.length();
    return file.read(head.address(), size, "a local heap's data");
}

// The name at `offset` of a local heap's data, to its terminating zero.
function nameAt(heap, offset) {
    const end = heap.indexOf(0, offset);
    return new TextDecoder().decode(heap.subarray(offset, end < 0 ? heap.length : end));
}

// The symbol table nodes of a group's B-tree (type 0), its leaves' children, in order.
async function symbolNodes(file, address, depth = 0) {
    const { sizes } = file;
    if (depth > 64) {
        throw damagedHdf5("a group's B-tree is deeper than any file's");
    }
    const head = new Cursor(await file.read(address, 8 + 2 * sizes.offset, "a group's B-tree node"), sizes);
    head.signature("TREE", "a group's B-tree node");
    const [type, level, used] = [head.u8(), head.u8(), head.u16()];
    if (type !== 0) {
        throw damagedHdf5("a group's B-tree holds chunks");
    }
    // Keys (heap offsets, a length each) and children alternate: key, child, key, ..., key.
    const body = new Cursor(await file.read(address + 8 + 2 * sizes.offset, used * (sizes.length + sizes.offset) + sizes.length, "a group's B-tree node"), sizes);
    const children = [];
    for (let index = 0; index < used; index++) {
        body.length();
        children.push(body.address());
    }
    if (level === 0) {
        return children;
    }
    const nested = [];
    for (const child of children) {
        nested.push(...await symbolNodes(file, child, depth + 1));
    }
    return nested;
}

/** The members of the group whose header holds `messages` (headers.js): name -> object header address. */
export async function membersOf(file, messages) {
    const { sizes } = file;
    const members = new Map();
    const table = messages.find(({ type }) => type === MESSAGES.symbolTable);
    if (table) {
        const { tree, heap } = symbolTableOf(table.bytes, sizes);
        const names = await localHeap(file, heap);
        for (const node of tree === null ? [] : await symbolNodes(file, tree)) {
            const head = new Cursor(await file.read(node, 8, "a symbol table node"), sizes);
            head.signature("SNOD", "a symbol table node");
            head.skip(2);
            const count = head.u16();
            const entries = new Cursor(await file.read(node + 8, count * (2 * sizes.offset + 24), "a symbol table node"), sizes);
            for (let index = 0; index < count; index++) {
                const name = nameAt(names, entries.address());
                members.set(name, entries.address());
                entries.skip(24);
            }
        }
        return members;
    }
    const info = messages.find(({ type }) => type === MESSAGES.linkInfo);
    if (info && denseLinksOf(info.bytes, sizes) !== null) {
        throw damagedHdf5("a group keeps its links in a fractal heap (a group of many members written with libver \"latest\"), which is not read");
    }
    for (const { type, bytes } of messages) {
        if (type === MESSAGES.link) {
            const link = linkOf(bytes, sizes);
            if (link.address !== undefined) {
                members.set(link.name, link.address);
            }
        }
    }
    return members;
}
