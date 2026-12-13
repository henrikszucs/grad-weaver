// HDF5 object headers: the messages that say what an object is (a group's links or symbol table,
// a dataset's dataspace, datatype, layout and filters, everyone's attributes). Version 1 (what
// h5py writes by default: a 16-byte prefix, messages 8-byte aligned) and version 2 ("OHDR", with
// libver "latest": 1-byte types, flags for times and attribute phases, a checksum), each with its
// continuation blocks ("OCHK" in version 2), read where the continuation messages say they are.

import { Cursor, damagedHdf5 } from "./bytes.js";

/** Message types by name, as the format numbers them. */
export const MESSAGES = {
    "nil": 0x00, "dataspace": 0x01, "linkInfo": 0x02, "datatype": 0x03, "fillValueOld": 0x04, "fillValue": 0x05,
    "link": 0x06, "externalFiles": 0x07, "layout": 0x08, "groupInfo": 0x0a, "filters": 0x0b, "attribute": 0x0c,
    "continuation": 0x10, "symbolTable": 0x11, "modified": 0x12, "attributeInfo": 0x15
};

// The most messages an object's header may hold, past which it is taken for damaged.
const MOST_MESSAGES = 100000;

// The messages of a version 1 block: { type, flags, bytes }, continuations queued in `blocks`.
function version1Messages(cursor, messages, blocks, sizes) {
    while (cursor.left >= 8) {
        const type = cursor.u16();
        const size = cursor.u16();
        const flags = cursor.u8();
        cursor.skip(3);
        const bytes = cursor.take(size);
        if (type === MESSAGES.continuation) {
            const within = new Cursor(bytes, sizes);
            blocks.push({ "address": within.address(), "length": within.length(), "version": 1 });
        } else if (type !== MESSAGES.nil) {
            messages.push({ type, flags, bytes });
        }
    }
}

// The messages of a version 2 block (its checksum left out), `order`: whether each has a creation order.
function version2Messages(cursor, messages, blocks, sizes, order) {
    while (cursor.left >= (order ? 6 : 4)) {
        const type = cursor.u8();
        const size = cursor.u16();
        const flags = cursor.u8();
        if (order) {
            cursor.skip(2);
        }
        const bytes = cursor.take(size);
        if (type === MESSAGES.continuation) {
            const within = new Cursor(bytes, sizes);
            blocks.push({ "address": within.address(), "length": within.length(), "version": 2 });
        } else if (type !== MESSAGES.nil) {
            messages.push({ type, flags, bytes });
        }
    }
}

/**
 * The messages of the object header at `address` of `file` (file.js): [{ type, flags, bytes }],
 * in order, its continuation blocks read too.
 */
export async function headerMessages(file, address) {
    const { sizes } = file;
    const prefix = await file.read(address, Math.min(16, file.size - file.base - address), "an object header");
    const messages = [];
    const blocks = [];
    let order = false;
    if (new TextDecoder().decode(prefix.subarray(0, 4)) === "OHDR") {
        const head = new Cursor(prefix, sizes, 4);
        if (head.u8() !== 2) {
            throw damagedHdf5("an object header of version 2 is of another version");
        }
        const flags = head.u8();
        order = (flags & 0x04) !== 0;
        const skipped = ((flags & 0x20) ? 16 : 0) + ((flags & 0x10) ? 4 : 0);
        const width = 1 << (flags & 0x03);
        const start = 6 + skipped + width;
        const sizeBytes = await file.read(address + 6 + skipped, width, "an object header");
        const size = new Cursor(sizeBytes, sizes).uint(width);
        const chunk = await file.read(address + start, size, "an object header's messages");
        version2Messages(new Cursor(chunk, sizes), messages, blocks, sizes, order);
    } else {
        const head = new Cursor(prefix, sizes);
        if (head.u8() !== 1) {
            throw damagedHdf5(`an object header is of version ${prefix[0]}, where 1 and 2 are read`);
        }
        head.skip(1);
        head.u16();
        head.u32();
        const size = head.u32();
        version1Messages(new Cursor(await file.read(address + 16, size, "an object header's messages"), sizes), messages, blocks, sizes);
    }
    for (let index = 0; index < blocks.length; index++) {
        const { address: at, length, version } = blocks[index];
        if (at === null || index > MOST_MESSAGES) {
            throw damagedHdf5("an object header continues where nothing is");
        }
        const block = await file.read(at, length, "an object header's continuation");
        if (version === 2) {
            const cursor = new Cursor(block.subarray(0, Math.max(length - 4, 0)), sizes);
            cursor.signature("OCHK", "an object header's continuation");
            version2Messages(cursor, messages, blocks, sizes, order);
        } else {
            version1Messages(new Cursor(block, sizes), messages, blocks, sizes);
        }
        if (messages.length > MOST_MESSAGES) {
            throw damagedHdf5("an object header has too many messages", RangeError);
        }
    }
    return messages;
}
