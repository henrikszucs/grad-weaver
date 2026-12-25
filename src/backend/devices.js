// Choosing a GPU (docs/plans/2026-12-02-choosing-a-gpu.md): the `device` option of a resource is
// an index into the GPUs a backend lists (listDevices() of its module: { index, name, vendor,
// powerPreference }), or a name, which a listed GPU's name or vendor holds, compared without
// case, spaces or punctuation.

const normalized = (text) => String(text ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");

// The listed GPUs, for an error.
const listOf = (listed) => (listed.length === 0 ? "none here" : listed.map(({ index, name }) => `${index}: "${name}"`).join(", "));

/**
 * The listed GPU that `device` chooses, or null for a name that no listed GPU holds (a backend
 * may look further: Dawn by name). Throws for an index out of the list, a name that several hold,
 * or a `device` that is neither.
 */
export function chooseDevice(listed, device, backend) {
    if (typeof device === "number") {
        if (!Number.isInteger(device) || device < 0 || device >= listed.length) {
            throw new RangeError(`Backend "${backend}" has no GPU ${device}. Its GPUs (gw.backend.listDevices("${backend}")): ${listOf(listed)}.`);
        }
        return listed[device];
    }
    const wanted = normalized(device);
    if (typeof device !== "string" || wanted === "") {
        throw new TypeError(`The "device" option of a resource is the index or the name of a GPU (gw.backend.listDevices()), not ${JSON.stringify(device)}.`);
    }
    const matches = listed.filter(({ name, vendor }) => normalized(name).includes(wanted) || normalized(vendor).includes(wanted));
    // A GPU's whole name chooses it, also where another's name contains it.
    const exact = listed.filter(({ name }) => normalized(name) === wanted);
    if (exact.length === 1) {
        return exact[0];
    }
    if (matches.length > 1) {
        throw new RangeError(`Several GPUs of backend "${backend}" are named "${device}": ${listOf(matches)}. Choose one by its index or a longer name.`);
    }
    return matches[0] ?? null;
}

// The error for a name that no GPU has.
export function noDeviceNamed(listed, device, backend, detail = "") {
    return new RangeError(`Backend "${backend}" has no GPU named "${device}". Its GPUs (gw.backend.listDevices("${backend}")): ${listOf(listed)}.${detail}`);
}
