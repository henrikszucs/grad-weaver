// What a PyTorch file's pickle holds, read out of its records (the values of
// src/formats/pickle/values.js): the tensors, each a record of _rebuild_tensor_v2 (or _v3, or the
// records that wrap one: a Parameter, _rebuild_from_type_v2), its storage named by a persistent id
// ("storage", class, key, location, size); and the state dict among a file's dicts: the dict of
// tensors a state dict is, or in a checkpoint the one dict that holds tensors, or the one `key`
// names. A module (a whole one, or TorchScript's: modules.js) counts as a dict of its tensors,
// named as its state_dict() names them. The globals are matched by name, among those torch.load(weights_only=True) allows; nothing
// is ever built or called.

import { dtypeCode, storageCode } from "./dtypes.js";
import { modulesOf } from "./modules.js";

// The records that rebuild a tensor of a storage, and those that wrap one (their tensor first).
const REBUILDS = new Set(["torch._utils._rebuild_tensor", "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor_v3"]);
const WRAPPERS = new Set(["torch._utils._rebuild_parameter", "torch._utils._rebuild_parameter_with_state", "torch.nn.parameter.Parameter", "torch._utils._rebuild_device_tensor_from_cpu_tensor"]);
// Tensors of kinds that GradWeaver does not read: listed as skipped.
const OTHERS = new Set(["torch._utils._rebuild_qtensor", "torch._utils._rebuild_sparse_tensor", "torch._utils._rebuild_nested_tensor", "torch._utils._rebuild_meta_tensor_no_storage", "torch._utils._rebuild_wrapper_subclass", "torch._utils._rebuild_device_tensor_from_numpy"]);

const isCount = (value) => Number.isSafeInteger(value) && value >= 0;

/**
 * The records of the values `pickle` makes of a file, given its classes: { isCall, nameOf,
 * itemsOf, isPersistent }, so that this file needs no import of the codecs (which load on demand).
 */
export function recordsOf({ PickleCall, PickleGlobal, PickleTuple, PicklePersistent }, damaged) {
    const nameOf = (value) => (value instanceof PickleCall && value.callee instanceof PickleGlobal ? String(value.callee) : null);
    // A tuple or torch.Size of counts, as a list; null where it is not one.
    const countsOf = (value) => {
        const items = value instanceof PickleTuple ? value.items : (nameOf(value) === "torch.Size" && value.args[0] instanceof PickleTuple ? value.args[0].items : null);
        return items !== null && items.every(isCount) ? items : null;
    };
    // The storage of a persistent id: { key, code, size, untyped }.
    const storageOf = (value) => {
        const id = value instanceof PicklePersistent && value.id instanceof PickleTuple ? value.id.items : null;
        if (id === null || id[0] !== "storage" || !(id[1] instanceof PickleGlobal) || typeof id[2] !== "string" || !isCount(id[4])) {
            throw damaged("a tensor's storage is not named as torch.save names one");
        }
        const name = String(id[1]);
        // Files before PyTorch 1.6 may name a view of a storage: (view key, offset, size) after it.
        const view = id[5] instanceof PickleTuple && isCount(id[5].items[1]) ? id[5].items[1] : 0;
        return { "key": id[2], "untyped": name === "torch.storage.UntypedStorage", "code": storageCode(name), "size": id[4], name, view };
    };

    /**
     * The tensor a value is: { storage, offset, shape, stride, code, type } (code null for a dtype
     * GradWeaver lacks, `type` its name for the message); { skipped: name } for a kind of tensor
     * that is not read; null for anything else.
     */
    function tensorOf(value, depth = 0) {
        const name = nameOf(value);
        if (name === null || depth > 8) {
            return null;
        }
        if (WRAPPERS.has(name)) {
            return tensorOf(value.args[0], depth + 1);
        }
        if (name === "torch._tensor._rebuild_from_type_v2" && value.args[2] instanceof PickleTuple) {
            return tensorOf(new PickleCall(value.args[0], value.args[2].items), depth + 1);
        }
        if (OTHERS.has(name)) {
            return { "skipped": name };
        }
        if (!REBUILDS.has(name)) {
            return null;
        }
        const [storageId, offset, size, stride] = value.args;
        const storage = storageOf(storageId);
        const shape = countsOf(size);
        const strides = countsOf(stride);
        if (!isCount(offset) || shape === null || strides === null || shape.length !== strides.length) {
            throw damaged("a tensor's offset, size or stride is not counts");
        }
        let code = storage.code;
        let type = storage.name;
        if (name === "torch._utils._rebuild_tensor_v3") {
            const dtype = value.args[6];
            type = dtype instanceof PickleGlobal ? String(dtype) : "an unnamed dtype";
            code = dtype instanceof PickleGlobal ? dtypeCode(type) : null;
        }
        return { storage, "offset": offset + storage.view, shape, "stride": strides, code, type };
    }

    /** Every storage a pickle's values name, by key: Map key -> { code } (of its class). */
    function storagesOf(top) {
        const storages = new Map();
        const seen = new Set();
        const pending = [top];
        while (pending.length > 0) {
            const value = pending.pop();
            if (value === null || typeof value !== "object" || seen.has(value)) {
                continue;
            }
            seen.add(value);
            if (value instanceof PicklePersistent && value.id instanceof PickleTuple && value.id.items[0] === "storage" && value.id.items[1] instanceof PickleGlobal) {
                storages.set(value.id.items[2], { "code": storageCode(String(value.id.items[1])) });
            }
            const items = value instanceof PickleCall ? [value.callee, value.state, ...value.args, ...value.items, ...value.entries.flat()]
                : value instanceof PickleTuple ? value.items
                    : value instanceof Map ? [...value].flat() : (Array.isArray(value) ? value : (value instanceof PicklePersistent ? [value.id] : []));
            for (const item of items) {
                pending.push(item);
            }
        }
        return storages;
    }

    // The entries of a dict (a dict, an OrderedDict), or null for anything else.
    const entriesOf = (value) => {
        if (value instanceof Map) {
            return [...value];
        }
        return nameOf(value) === "collections.OrderedDict" ? value.entries : null;
    };

    const modules = modulesOf({ PickleCall, PickleGlobal, PickleTuple }, tensorOf);

    /**
     * The tensors of a file's object: { tensors: Map name -> tensor, skipped }, `skipped` the
     * globals it names that PyTorch's safe loader does not allow, and the kinds of tensor not read. The object is a
     * state dict, or a dict that holds one, at `key` ("model", "state_dict.encoder": the keys of
     * the dicts on the way, joined by "."), or at the one place where a dict holds tensors.
     */
    function stateDictOf(top, key) {
        const found = [];
        const seen = new Set();
        const visit = (value, path) => {
            if (seen.has(value) || path.length > 32) {
                return;
            }
            if (modules.isModule(value)) {
                seen.add(value);
                const tensors = modules.moduleTensors(value);
                if (tensors.length > 0) {
                    found.push({ path, tensors });
                }
                return;
            }
            const entries = entriesOf(value);
            if (entries === null) {
                return;
            }
            seen.add(value);
            const tensors = entries.filter(([name, item]) => typeof name === "string" && tensorOf(item) !== null);
            if (tensors.length > 0) {
                found.push({ path, tensors });
            }
            for (const [name, item] of entries) {
                if (typeof name === "string") {
                    visit(item, [...path, name]);
                }
            }
        };
        visit(top, []);
        const shown = (path) => (path.length === 0 ? "the file itself" : `"${path.join(".")}"`);
        if (key !== undefined) {
            const chosen = found.find(({ path }) => path.join(".") === key);
            if (chosen === undefined) {
                throw new Error(`The PyTorch file has no dict of tensors at "${key}"; it has ${found.length === 0 ? "none" : found.map(({ path }) => shown(path)).join(", ")}.`);
            }
            found.splice(0, found.length, chosen);
        }
        if (found.length === 0) {
            throw new Error("The PyTorch file holds no dict of tensors: it is not a state dict, a module, nor a checkpoint that holds one.");
        }
        if (found.length > 1) {
            throw new Error(`The PyTorch file holds tensors in several dicts: ${found.map(({ path }) => shown(path)).join(", ")}. Say which with { key }, such as { key: "${found.find(({ path }) => path.length > 0)?.path.join(".") ?? ""}" }.`);
        }
        const tensors = new Map();
        const skipped = new Set(modules.skippedOf(top));
        for (const [name, item] of found[0].tensors) {
            const tensor = tensorOf(item);
            if (tensor.skipped) {
                skipped.add(tensor.skipped);
            } else {
                tensors.set(name, tensor);
            }
        }
        return { tensors, "skipped": [...skipped].sort() };
    }

    return { tensorOf, stateDictOf, storagesOf };
}
