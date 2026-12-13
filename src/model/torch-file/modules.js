// The modules of PyTorch's files, read out of their records and never built: a whole module that
// torch.save(model) pickled (its class's record, whose state holds _parameters, _buffers and
// _modules), and a TorchScript archive's (`__torch__` classes, their tensors and submodules as
// attributes); their tensors named as state_dict() names them ("features.0.weight"). And the
// globals a file names that PyTorch's safe loader does not allow (allowlist.js), listed as skipped.

import { isAllowed } from "./allowlist.js";

// The most objects a walk over a pickle's values visits: a pickle of 100 MB makes fewer.
const MOST_OBJECTS = 100_000_000;

/** What reads modules of the values of a pickle: { isModule, moduleTensors, skippedOf }. */
export function modulesOf({ PickleCall, PickleGlobal, PickleTuple }, tensorOf) {
    const calleeOf = (value) => (value instanceof PickleCall && value.callee instanceof PickleGlobal ? value.callee : null);
    const isScripted = (value) => calleeOf(value)?.module.startsWith("__torch__") === true;
    const stateOf = (value) => (value instanceof PickleCall && value.state instanceof Map ? value.state : null);
    // A dict's entries (a dict, or an OrderedDict's record), or none.
    const entriesOf = (value) => (value instanceof Map ? [...value] : (String(calleeOf(value)) === "collections.OrderedDict" ? value.entries : []));
    // The names of a set (a set, or set(list)'s record).
    const namesOf = (value) => {
        if (value instanceof Set) {
            return new Set(value);
        }
        const list = value instanceof PickleCall ? value.args[0] : null;
        return new Set(Array.isArray(list) ? list : []);
    };

    /** Whether a value is a module: of nn.Module's state (_parameters, _modules), or TorchScript's. */
    const isModule = (value) => stateOf(value) !== null && (stateOf(value).has("_parameters") || stateOf(value).has("_modules") || isScripted(value));

    /** A module's tensors as state_dict() orders and names them: [[name, record], ...]. */
    function moduleTensors(top) {
        const result = [];
        const seen = new Set();
        const visit = (module, prefix) => {
            if (seen.has(module)) {
                return;
            }
            seen.add(module);
            const state = stateOf(module);
            if (isScripted(module) && !state.has("_parameters")) {
                for (const [name, value] of state) {
                    if (tensorOf(value) !== null) {
                        result.push([`${prefix}${name}`, value]);
                    } else if (isModule(value)) {
                        visit(value, `${prefix}${name}.`);
                    }
                }
                return;
            }
            const transient = namesOf(state.get("_non_persistent_buffers_set"));
            for (const [name, value] of entriesOf(state.get("_parameters"))) {
                if (value !== null) {
                    result.push([`${prefix}${name}`, value]);
                }
            }
            for (const [name, value] of entriesOf(state.get("_buffers"))) {
                if (value !== null && !transient.has(name)) {
                    result.push([`${prefix}${name}`, value]);
                }
            }
            for (const [name, value] of entriesOf(state.get("_modules"))) {
                if (isModule(value)) {
                    visit(value, `${prefix}${name}.`);
                }
            }
        };
        visit(top, "");
        return result;
    }

    /** The names of the globals a pickle's values name that PyTorch's safe loader does not allow, sorted. */
    function skippedOf(top) {
        const skipped = new Set();
        const seen = new Set();
        const pending = [top];
        // One at a time: a list of a million items would overflow a spread's arguments.
        const add = (items) => {
            for (const item of items) {
                pending.push(item);
            }
        };
        while (pending.length > 0) {
            const value = pending.pop();
            if (value === null || typeof value !== "object" || seen.has(value)) {
                continue;
            }
            seen.add(value);
            if (seen.size > MOST_OBJECTS) {
                throw new RangeError("The PyTorch file's pickle holds more objects than are walked.");
            }
            if (value instanceof PickleGlobal) {
                if (!isAllowed(value.module, value.name)) {
                    skipped.add(String(value));
                }
            } else if (value instanceof PickleCall) {
                add([value.callee, value.state]);
                add(value.args);
                add(value.items);
                add(value.entries.flat());
            } else if (value instanceof PickleTuple) {
                add(value.items);
            } else if (Array.isArray(value) || value instanceof Set) {
                add(value);
            } else if (value instanceof Map) {
                add([...value].flat());
            } else if (value.id !== undefined) {
                pending.push(value.id);
            }
        }
        return [...skipped].sort();
    }

    return { isModule, moduleTensors, skippedOf };
}
