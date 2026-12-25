// The HDF5 reader (a codec that knows nothing of models): what h5py writes by default (superblock
// 0, version 1 object headers, symbol-table groups) and with libver "latest" (superblock 2 and 3,
// version 2 headers, groups of link messages), read where its structures are, from a Uint8Array
// or a Blob. openHdf5() gives the root group; a group gives its members by name, a dataset its
// shape, datatype and values, both their attributes. Keras's files (.h5, .weights.h5, the weights of
// a .keras) are read through it.

import { Cursor, damagedHdf5 } from "./bytes.js";
import { openFile } from "./file.js";
import { membersOf } from "./groups.js";
import { headerMessages, MESSAGES } from "./headers.js";
import { attributeOf, dataspaceOf, datatypeAt, filtersOf, layoutOf } from "./messages.js";
import { datasetBytes, valuesOf } from "./values.js";

const SHARED = 0x02;
const countOf = (shape) => (shape === null ? 0 : shape.reduce((product, size) => product * size, 1));

// The object at `address`: a group or a dataset (see openHdf5()).
async function objectAt(file, address, path) {
    const messages = await headerMessages(file, address);
    const find = (type) => messages.find((message) => message.type === type);
    if (messages.some(({ type, flags }) => (flags & SHARED) && type !== MESSAGES.attribute)) {
        throw damagedHdf5(`object "${path}" shares a message with others (a committed datatype), which is not read`);
    }
    const info = find(MESSAGES.attributeInfo);
    const attributes = async () => {
        if (info && new Cursor(info.bytes, file.sizes, 2 + ((info.bytes[1] & 0x01) ? 2 : 0)).address() !== null) {
            throw damagedHdf5(`object "${path}" keeps its attributes in a fractal heap (many or large attributes, libver "latest"), which is not read`);
        }
        const result = Object.create(null);
        for (const { type, bytes } of messages) {
            if (type === MESSAGES.attribute) {
                const { name, datatype, shape, data } = attributeOf(bytes, file.sizes);
                result[name] = { shape, ...await valuesOf(file, datatype, data, countOf(shape)) };
            }
        }
        return result;
    };
    const layout = find(MESSAGES.layout);
    if (layout) {
        if (!find(MESSAGES.dataspace) || !find(MESSAGES.datatype)) {
            throw damagedHdf5(`dataset "${path}" has no shape or no datatype`);
        }
        const shape = dataspaceOf(find(MESSAGES.dataspace).bytes, file.sizes) ?? [];
        const datatype = datatypeAt(new Cursor(find(MESSAGES.datatype).bytes, file.sizes));
        const filters = find(MESSAGES.filters) ? filtersOf(find(MESSAGES.filters).bytes, file.sizes) : [];
        return {
            "kind": "dataset", path, shape, datatype, attributes,
            "read": async () => ({ shape, ...await valuesOf(file, datatype, await datasetBytes(file, layoutOf(layout.bytes, file.sizes), filters, shape, datatype.size), countOf(shape)) })
        };
    }
    let members = null;
    const group = {
        "kind": "group", path, attributes,
        // name -> object header address
        "members": async () => {
            members ??= await membersOf(file, messages);
            return members;
        },
        // The object at a path below the group ("layers/dense/vars"), or null where there is none.
        "get": async (relative) => {
            let current = group;
            for (const name of relative.split("/").filter(Boolean)) {
                if (current.kind !== "group") {
                    return null;
                }
                const at = (await current.members()).get(name);
                if (at === undefined) {
                    return null;
                }
                current = await objectAt(file, at, `${current.path === "/" ? "" : current.path}/${name}`);
            }
            return current;
        }
    };
    return group;
}

/**
 * Opens an HDF5 file: resolves to its root group, { kind: "group", path, attributes(), members(),
 * get(path) }; get() resolves to a group, a dataset { kind: "dataset", path, shape, datatype,
 * attributes(), read() }, or null. attributes() resolves to name -> { shape, dtype, values }, read()
 * to { shape, dtype, values } (values.js says which dtypes).
 */
export async function openHdf5(source, kind = "HDF5 file") {
    const file = await openFile(source, kind);
    return objectAt(file, file.root, "/");
}
