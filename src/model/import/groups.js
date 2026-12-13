// Tensors handed over by a file's reader one at a time, gathered into the groups that make each
// weight (most weights one tensor; a quantized one its codes and scale; an LSTM's bias PyTorch's
// two), so that each weight is placed as soon as its group is read and the tensors let go: the
// host holds the tensors of groups not yet complete, not every tensor of the file.

/**
 * The take() of a reader (file/reader.js, ../safetensors/reader.js) for `groups`, Map weight name
 * -> the keys of the tensors it is made of: awaits give(name, tensors) once all of a weight's
 * keys are read, the tensors in the order of its keys, and keeps a tensor no longer than the last
 * group that needs it. Keys of no group are let go at once.
 */
export function grouped(groups, give) {
    const users = new Map();
    const left = new Map();
    for (const [name, keys] of groups) {
        left.set(name, new Set(keys));
        for (const key of new Set(keys)) {
            users.set(key, [...users.get(key) ?? [], name]);
        }
    }
    const held = new Map();
    const waiting = new Map([...users].map(([key, names]) => [key, names.length]));
    return async (key, tensor) => {
        const names = users.get(key);
        if (names === undefined) {
            return;
        }
        held.set(key, tensor);
        for (const name of names) {
            const missing = left.get(name);
            missing.delete(key);
            if (missing.size > 0) {
                continue;
            }
            const keys = groups.get(name);
            await give(name, keys.map((each) => held.get(each)));
            for (const each of new Set(keys)) {
                waiting.set(each, waiting.get(each) - 1);
                if (waiting.get(each) === 0) {
                    held.delete(each);
                }
            }
        }
    };
}
