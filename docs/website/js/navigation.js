// The side navigation of the documentation, the lessons and the demos: a column beside the page
// on large screens, and the same links in a drawer on others, which the header's menu button
// opens. Its groups fold, and a page with subpages has a submenu of them. The router
// marks where one is: the link of the page shown (of a demo, every link to it: one demo may be in
// several groups), opening its group and submenu.

import { DOC_PAGES, DOCS, LESSON_PAGES, LESSONS } from "./routes.js";
import { DEMO_GROUPS, demosOf } from "./demos/index.js";
import { CHEVRON, escape } from "./pages.js";

const side = document.getElementById("side");
const menu = document.getElementById("side-menu");
const drawer = document.getElementById("side-drawer");
const drawerTitle = document.getElementById("side-title");

const link = (href, path, icon, title, description = null, label = "") => `<a class="wave" href="${href}" data-path="${escape(path)}"${description === null ? "" : ` title="${escape(description)}"`}>${icon === null ? "" : `<i>${icon}</i>`}<span>${escape(title)}</span>${label}</a>`;

// The label of a demo that is planned.
const SOON = "<span class=\"planned\">Soon</span>";

const group = (title, open, entries) => `<details class="side-group"${open ? " open" : ""}><summary>${escape(title)}${CHEVRON}</summary><div class="side-pages">${entries}</div></details>`;

/**
 * A book's pages (routes.js), at #/<book>/...: each group folds (open at first if it says `open`,
 * as the documentation's Basics and Reference do), and a page with subpages has a submenu of
 * them, folded at first.
 */
function bookNavigation(book, groups, pages) {
    const pageLink = (doc) => link(`#/${book}/${doc.path}`, doc.path, doc.icon, doc.title, doc.description);
    return groups.map(({ "group": title, open = false, "pages": entries }) => group(title, open, entries.map(({ slug }) => {
        const page = pages.find((doc) => doc.path === slug);
        const children = pages.filter((doc) => doc.parent === page);
        if (children.length === 0) {
            return pageLink(page);
        }
        return `<div class="side-parent">${pageLink(page)}<details class="side-sub" data-parent="${page.path}">`
            + `<summary class="circle" aria-label="The pages of ${escape(page.title)}" title="The pages of ${escape(page.title)}">${CHEVRON}</summary>`
            + `<div class="side-children">${children.map(pageLink).join("")}</div></details></div>`;
    }).join(""))).join("");
}

/**
 * The demos: all of them first, then a group per task, open, each with every demo it has; a
 * group without one says so, and a planned demo is labelled.
 */
function demosNavigation() {
    const all = link("#/demos", "", "apps", "All demos");
    return all + DEMO_GROUPS.map(({ slug, title }) => {
        const demos = demosOf(slug);
        const entries = demos.length === 0
            ? "<p class=\"side-empty\"><span class=\"planned\">Not implemented yet</span></p>"
            : demos.map((demo) => link(`#/demos/${demo.slug}`, demo.slug, demo.icon, demo.title, null, demo.draft ? SOON : "")).join("");
        return group(title, true, entries);
    }).join("");
}

const AREAS = {
    "learn": { "title": "Learn", "build": () => bookNavigation("learn", LESSONS, LESSON_PAGES) },
    "docs": { "title": "Documentation", "build": () => bookNavigation("docs", DOCS, DOC_PAGES) },
    "demos": { "title": "Demos", "build": demosNavigation }
};

/** Fills the side column's and the drawer's navigation of each area. */
export function startNavigation() {
    for (const nav of document.querySelectorAll(".side-nav[data-area]")) {
        nav.innerHTML = AREAS[nav.dataset.area].build();
    }
}

/**
 * Shows the navigation of the route's area, or none, and marks the page shown in it: a page of a
 * book (and the page whose subpage it is), a demo, or the list of all demos.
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
    const path = route.doc?.path ?? route.item?.slug ?? "";
    const parent = route.doc?.parent?.path;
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
