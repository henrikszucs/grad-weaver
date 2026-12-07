// The site's shelves of interactive pages: the tools (#/tools) and the demos (#/demos). A shelf
// is a list page (pages/<shelf>.html, with an element [data-item-list] for the list and one
// [data-item-empty] shown while it is empty) and a page per item (#/<shelf>/<slug>), which the
// item's module draws (see tools/index.js and demos/index.js). A shelf with `groups` is laid out
// as the documentation is: a side navigation of its groups, its list page a section per group
// (#/<shelf>/<group>), and an item's page with the way up, its groups and a pager.

import { DEMO_GROUPS, DEMOS } from "./demos/index.js";
import { TOOLS } from "./tools/index.js";

export const SHELVES = {
    "tools": { "title": "Tools", "items": TOOLS, "all": "All tools", "groups": null },
    "demos": { "title": "Demos", "items": DEMOS, "all": "All demos", "groups": DEMO_GROUPS }
};

/** The shelf of an address's first part, or null. */
export function shelfOf(area) {
    return Object.hasOwn(SHELVES, area) ? SHELVES[area] : null;
}
