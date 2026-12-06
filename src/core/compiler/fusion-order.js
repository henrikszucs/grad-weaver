// The groups of fusion (fusion.js) and which of them needs which: every group has the groups it
// reads from (`sources`), the groups that read from it (`readers`), and a rank (`order`) that is
// lower than the rank of every group that reads from it, a topological order kept up as groups
// gain sources and merge (as Pearce and Kelly's algorithm does: only the groups between the two
// ends of a new dependency are ranked again). With it, whether a group needs another is answered
// by looking only at the groups ranked between the two, and mostly by the ranks alone, where a
// walk over everything a group needs made fusion quadratic in the length of a program.

/**
 * The groups of one fuse(): makes them, links them, merges them, and answers `dependsOn()`.
 * A group is { fusable, key, shape, members, sources, readers, order, index, merged }.
 */
export class FusionGroups {
    // Every group made, in the order they were made; a group merged into another is `merged`.
    #all = [];
    #nextOrder = 0;

    // A new group, which reads from nothing yet: ranked after every group there is.
    create(fusable, key, shape) {
        const group = { fusable, key, shape, "members": [], "sources": new Set(), "readers": new Set(), "order": this.#nextOrder++, "merged": false };
        this.#all.push(group);
        return group;
    }

    // The groups that are left, in the order they were made.
    list() {
        return this.#all.filter((group) => !group.merged);
    }

    // `group` reads from `source` from now on. Must not make a cycle (see dependsOn()).
    link(group, source) {
        group.sources.add(source);
        source.readers.add(group);
        if (source.order > group.order) {
            this.#rankBefore(source, group);
        }
    }

    // True if `group` needs a result of `target`, directly or through other groups. A group that
    // needs `target` is ranked after it, so only such groups are walked.
    dependsOn(group, target) {
        if (group === target) {
            return true;
        }
        if (group.order < target.order) {
            return false;
        }
        const seen = new Set([group]);
        const pending = [group];
        while (pending.length > 0) {
            for (const source of pending.pop().sources) {
                if (source === target) {
                    return true;
                }
                if (source.order > target.order && !seen.has(source)) {
                    seen.add(source);
                    pending.push(source);
                }
            }
        }
        return false;
    }

    /**
     * Merges group `from` into group `into`: its members, its sources, and the groups that read
     * from it, which read from `into` instead. The two must not need each other through a group
     * outside them. The members are put in the program's order when fusion ends.
     */
    merge(into, from, groupOf) {
        for (const member of from.members) {
            into.members.push(member);
            groupOf.set(member.output, into);
        }
        // `from` leaves the graph first, then `into` takes its place link by link: each link is
        // one of the merged group's, so none makes a cycle.
        from.merged = true;
        from.sources.forEach((source) => source.readers.delete(from));
        from.readers.forEach((reader) => reader.sources.delete(from));
        for (const source of from.sources) {
            if (source !== into) {
                this.link(into, source);
            }
        }
        for (const reader of from.readers) {
            if (reader !== into) {
                this.link(reader, into);
            }
        }
    }

    // Ranks `source` before `group`, which reads from it but is ranked before it: the groups
    // between the two that `source` needs go first, in their order, then those that need `group`,
    // in theirs, on the ranks that all of them had.
    #rankBefore(source, group) {
        const needed = this.#reach(source, "sources", (other) => other.order > group.order);
        const needing = this.#reach(group, "readers", (other) => other.order < source.order);
        const byOrder = (a, b) => a.order - b.order;
        const moved = [...needed.sort(byOrder), ...needing.sort(byOrder)];
        const ranks = moved.map((each) => each.order).sort((a, b) => a - b);
        moved.forEach((each, position) => {
            each.order = ranks[position];
        });
    }

    // `start` and the groups reached from it along `direction` ("sources" or "readers") that
    // pass `between`.
    #reach(start, direction, between) {
        const reached = [start];
        const seen = new Set(reached);
        for (let next = 0; next < reached.length; next++) {
            for (const other of reached[next][direction]) {
                if (between(other) && !seen.has(other)) {
                    seen.add(other);
                    reached.push(other);
                }
            }
        }
        return reached;
    }
}
