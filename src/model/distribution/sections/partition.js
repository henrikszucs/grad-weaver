// Deciding where to cut a model: partition() divides a chain of layers among resources so that a
// step takes the least time and every resource can hold its part. A function of plain numbers (the
// costs are costs.js's and the resources' speeds measure.js's), so that tests try it on any case.
// Only one section computes at a time, so a step takes the sum of all its parts and transfers: the
// best division uses as few resources as hold the model, the fastest ones, cut where little
// travels.

// The most work the search may be: beyond it, neighbouring layers are joined first.
const SEARCH_LIMIT = 2e7;

// Joins the neighbours that work least together until `count` layers are left: their parts as
// [from, to) of the layers. Neighbours that must be on different resources stay apart.
function joined(layers, count) {
    const groups = layers.map((layer, index) => ({ "from": index, "to": index + 1, "work": layer.work, "on": layer.on ?? null }));
    while (groups.length > count) {
        let least = -1;
        for (let index = 0; index + 1 < groups.length; index++) {
            const [a, b] = [groups[index], groups[index + 1]];
            if ((a.on === b.on) && (least < 0 || a.work + b.work < groups[least].work + groups[least + 1].work)) {
                least = index;
            }
        }
        if (least < 0) {
            break;
        }
        const [a, b] = groups.splice(least, 2);
        groups.splice(least, 0, { "from": a.from, "to": b.to, "work": a.work + b.work, "on": a.on });
    }
    return groups;
}

/**
 * Divides layers among resources, each of which gets one run of neighbouring layers, or none.
 * - layers:    per layer { work, bytes, largest, crossing, on }: `bytes` what it holds on each
 *              resource, and `largest` what its work takes there beside that, of which a part needs
 *              only the largest at a time; `crossing` the bytes that travel where the model is cut
 *              behind it; and `on` the resource (its index) it must be on, or null
 * - resources: per resource { speed, limit, bandwidth, latency }: work per second; the bytes it can
 *              hold (Infinity for no limit); and the bytes per second and the seconds it takes to
 *              reach it
 * - bound:     the most seconds a part may take: its work, and what comes to it over its link
 *              (parts.js lowers it, to divide a model whose batch is cut into parts)
 * Returns the parts in order, [{ resource, from, to }] with the layers [from, to), or null if no
 * division fits. The search is exact (dynamic programming over the layers placed, the resources
 * used and the last of them), for as many layers as SEARCH_LIMIT allows.
 */
export function partition(layers, resources, { bound = Infinity } = {}) {
    const masks = 2 ** resources.length;
    const states = masks * resources.length;
    const most = Math.max(2 * resources.length, Math.floor(Math.sqrt(SEARCH_LIMIT / (states * resources.length))));
    const groups = joined(layers, most);
    // best[i][mask * resources + last]: the least time of the groups before i, and how it came.
    const best = Array.from({ "length": groups.length + 1 }, () => new Map());
    const transfer = (cut, a, b) => {
        const { crossing } = layers[groups[cut].to - 1];
        return [a, b].reduce((sum, each) => sum + 2 * resources[each].latency + crossing / resources[each].bandwidth, 0);
    };
    const extend = (start, time, mask, last, previous) => {
        for (let resource = 0; resource < resources.length; resource++) {
            if (mask & (1 << resource)) {
                continue;
            }
            const { speed, limit, bandwidth } = resources[resource];
            const before = time + (last === null ? 0 : transfer(start - 1, last, resource));
            const coming = last === null ? 0 : layers[groups[start - 1].to - 1].crossing / bandwidth;
            let work = 0;
            let bytes = 0;
            let largest = 0;
            for (let end = start; end < groups.length; end++) {
                const { from, to, on } = groups[end];
                if (on !== null && on !== resource) {
                    break;
                }
                for (let layer = from; layer < to; layer++) {
                    work += layers[layer].work;
                    bytes += layers[layer].bytes[resource];
                    largest = Math.max(largest, layers[layer].largest[resource]);
                }
                if (bytes + largest > limit || coming + work / speed > bound) {
                    break;
                }
                const key = (mask | (1 << resource)) * resources.length + resource;
                const total = before + work / speed;
                if (!(best[end + 1].get(key)?.time <= total)) {
                    best[end + 1].set(key, { "time": total, "mask": mask | (1 << resource), resource, "from": start, previous });
                }
            }
        }
    };
    extend(0, 0, 0, null, null);
    for (let index = 1; index < groups.length; index++) {
        for (const state of best[index].values()) {
            extend(index, state.time, state.mask, state.resource, state);
        }
    }
    let found = null;
    for (const state of best[groups.length].values()) {
        found = found === null || state.time < found.time ? state : found;
    }
    if (found === null) {
        return null;
    }
    const parts = [];
    for (let state = found, { to } = groups.at(-1); state !== null; state = state.previous) {
        const { from } = groups[state.from];
        parts.unshift({ "resource": state.resource, from, to });
        to = from;
    }
    return parts;
}
