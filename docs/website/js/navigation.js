// The side navigation of the documentation and of the demos: a column beside the page on large
// screens, and the same links in a drawer on others, which the header's menu button opens. Its
// groups fold, and a documentation page with subpages has a submenu of them. The router marks
// where one is: the link of the page shown (of a demo, every link to it: one demo may be in
// several groups), opening its group and submenu.

import { DOC_PAGES, DOCS } from "./routes.js";
import { DEMO_GROUPS, demosOf } from "./demos/index.js";
import { CHEVRON, escape } from "./pages.js";

const side = document.getElementById("side");
const menu = document.getElementById("side-menu");
const drawer = document.getElementById("side-drawer");
const drawerTitle = document.getElementById("side-title");

const link = (href, path, icon, title) => `<a class="wave" href="${href}" data-path="${escape(path)}">${icon === null ? "" : `<i>${icon}</i>`}<span>${escape(title)}</span></a>`;

const group = (title, open, entries) => `<details class="side-group"${open ? " open" : ""}><summary>${escape(title)}${CHEVRON}</summary><div class="side-pages">${entries}</div></details>`;

const docLink = (doc) => link(`#/docs/${doc.path}`, doc.path, doc.icon, doc.title);

/**
 * The documentation's pages: each group folds (open at first if it says `open`, as Basics and
 * Reference do), and a page with subpages has a submenu of them, folded at first.
 */
function docsNavigation() {
    return DOCS.map(({ "group": title, open = false, pages }) => group(title, open, pages.map(({ slug }) => {
        const page = DOC_PAGES.find((doc) => doc.path === slug);
        const children = DOC_PAGES.filter((doc) => doc.parent === page);
        if (children.length === 0) {
            return docLink(page);
        }
        return `<div class="side-parent">${docLink(page)}<details class="side-sub" data-parent="${page.path}">`
            + `<summary class="circle" aria-label="The pages of ${escape(page.title)}" title="The pages of ${escape(page.title)}">${CHEVRON}</summary>`
            + `<div class="side-children">${children.map(docLink).join("")}</div></details></div>`;
    }).join(""))).join("");
}

/**
 * The demos: all of them first, then a group per task, open, each with every demo it has; a
 * group without one says so.
 */
function demosNavigation() {
    const all = link("#/demos", "", "apps", "All demos");
    return all + DEMO_GROUPS.map(({ slug, title }) => {
        const demos = demosOf(slug);
        const entries = demos.length === 0
            ? "<p class=\"side-empty\"><span class=\"planned\">Not implemented yet</span></p>"
            : demos.map((demo) => link(`#/demos/${demo.slug}`, demo.slug, demo.icon, demo.title)).join("");
        return group(title, true, entries);
    }).join("");
}

const AREAS = {
    "docs": { "title": "Documentation", "build": docsNavigation },
    "demos": { "title": "Demos", "build": demosNavigation }
};

/** Fills the side column's and the drawer's navigation of each area. */
export function startNavigation() {
    for (const nav of document.querySelectorAll(".side-nav[data-area]")) {
        nav.innerHTML = AREAS[nav.dataset.area].build();
    }
}

/**
 * Shows the navigation of the route's area, or none, and marks the page shown in it: a
 * documentation page (and the page whose subpage it is), a demo, or the list of all demos.
 * Returns whether a navigation is shown.
 */
export function markSide(route) {
    const area = Object.hasOwn(AREAS, route.nav) ? route.nav : null;
    for (const nav of document.querySelectorAll(".side-nav[data-area]")) {
        nav.hidden = nav.dataset.area !== area;
    }
    side.hidden = area === null;
    menu.hidden = area === null;
    if (drawer.open) {
        globalThis.ui?.("#side-drawer");
    }
    if (area === null) {
        return false;
    }
    drawerTitle.textContent = AREAS[area].title;
    menu.setAttribute("aria-label", `${AREAS[area].title}: pages`);
    menu.title = `${AREAS[area].title}: pages`;
    const path = area === "docs" ? route.doc?.path : route.item?.slug ?? "";
    const parent = area === "docs" ? route.doc?.parent?.path : undefined;
    for (const each of document.querySelectorAll(`.side-nav[data-area="${area}"] a[data-path]`)) {
        each.classList.toggle("active", each.dataset.path === path);
        each.classList.toggle("within", each.dataset.path === parent);
        if (each.dataset.path === path) {
            each.setAttribute("aria-current", "page");
            const opens = each.closest(".side-group");
            if (opens !== null) {
                opens.open = true;
            }
        } else {
            each.removeAttribute("aria-current");
        }
    }
    for (const submenu of document.querySelectorAll(`.side-nav[data-area="${area}"] .side-sub`)) {
        if (submenu.dataset.parent === (parent ?? path)) {
            submenu.open = true;
        }
    }
    return true;
}
