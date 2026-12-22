// What the router adds to the pages it shows: a documentation page's menu of its sections, the
// way up from a subpage, and the links to the pages before and after it; and the shelves' pages:
// the list of tools or demos (the demos a section per group, as a documentation page is), and
// an item's page. The parts they share serve the lessons (lessons.js) and the news (posts.js)
// too. The side navigation is navigation.js's.

import { askToLoad } from "./gate.js";
import { DOC_PAGES } from "./routes.js";
import { SHELVES } from "./shelves.js";

export const escape = (text) => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

export const CHEVRON = "<i class=\"chevron\">expand_more</i>";

/**
 * A page of two sections or more gets a menu of them ("On this page", folded at first) after its
 * title, lead and illustration: links to `${base}/<id>` for each of its h2s with an id.
 */
export function addContents(page, base) {
    const sections = [...page.querySelectorAll("h2[id]")];
    const title = page.querySelector("h1");
    if (sections.length > 1 && title) {
        const toc = document.createElement("details");
        toc.className = "toc";
        toc.innerHTML = `<summary><i>toc</i><span class="max">On this page</span>${CHEVRON}</summary>`
            + `<nav aria-label="On this page">${sections.map((heading) => `<a class="wave" href="${base}/${heading.id}">${escape(heading.textContent)}</a>`).join("")}</nav>`;
        const lead = title.nextElementSibling?.classList.contains("lead") ? title.nextElementSibling : title;
        // After the page's illustration, if it has one.
        const art = lead.nextElementSibling?.classList.contains("art") ? lead.nextElementSibling : lead;
        art.after(toc);
    }
}

// The way up: a link to the page above, then this page's own name.
export const wayUp = (href, above, title) => `<nav class="doc-up" aria-label="Up"><a class="link" href="${href}">${escape(above)}</a><i>chevron_right</i><span>${escape(title)}</span></nav>`;

// The links to the pages before and after: [href, title] or undefined each, under their labels.
export const pager = (before, after, labels = ["Previous", "Next"]) => "<nav class=\"doc-pager wrap\">"
    + (before ? `<a class="wave" href="${before[0]}"><small>${labels[0]}</small><span>${escape(before[1])}</span></a>` : "")
    + (after ? `<a class="wave next" href="${after[0]}"><small>${labels[1]}</small><span>${escape(after[1])}</span></a>` : "")
    + "</nav>";

/**
 * A documentation page gets a menu of its sections, a subpage the way up to its page, and every
 * page the links to the pages before and after it.
 */
export function finishDoc(page, doc) {
    addContents(page, `#/docs/${doc.path}`);
    const title = page.querySelector("h1");
    if (doc.parent !== null && title) {
        title.insertAdjacentHTML("beforebegin", wayUp(`#/docs/${doc.parent.path}`, doc.parent.title, doc.title));
    }
    const index = DOC_PAGES.indexOf(doc);
    const address = (each) => each && [`#/docs/${each.path}`, each.title];
    page.insertAdjacentHTML("beforeend", pager(address(DOC_PAGES[index - 1]), address(DOC_PAGES[index + 1])));
}

// The label of an item that is planned (`draft`): a title and a description so far.
const COMING = "<span class=\"planned\">Coming soon</span>";

// An item's card, its title a heading of `level` (h2 on a list, h3 in a group's section).
const card = (area, item, level) => `<div class="s12 m6 l4">
    <a class="tool-card" href="#/${area}/${item.slug}"><article class="round wave">
        <i class="large">${item.icon}</i><${level} class="${level === "h2" ? "h6" : "h6 small"}">${escape(item.title)}</${level}><p>${escape(item.description)}</p>${item.draft ? COMING : ""}
    </article></a>
</div>`;

/**
 * A shelf's page lists its items as cards in its [data-item-list] (a grid), or says that there
 * are none yet. A shelf with groups (its list not a grid) gets a section per group (its id the group's slug), with the cards of its items, or a label
 * where it has none yet; an item may be in several. Then the page gets its menu of sections.
 */
export function listItems(page, area) {
    const list = page.querySelector("[data-item-list]");
    const empty = page.querySelector("[data-item-empty]");
    if (list === null) {
        return;
    }
    const { items, groups } = SHELVES[area];
    if (groups === null) {
        list.innerHTML = items.map((item) => card(area, item, "h2")).join("");
    } else {
        list.innerHTML = groups.map(({ slug, title, description }) => {
            const members = items.filter((item) => item.groups.includes(slug));
            const cards = members.length === 0
                ? "<p><span class=\"planned\">Not implemented yet</span></p>"
                : `<div class="grid">${members.map((item) => card(area, item, "h3")).join("")}</div>`;
            return `<h2 class="h6" id="${slug}">${escape(title)}</h2><p>${escape(description)}</p>${cards}`;
        }).join("");
        addContents(page, `#/${area}`);
    }
    if (empty !== null) {
        empty.hidden = items.length > 0;
    }
}

/**
 * An item's page (a tool's, a demo's), before the item is drawn into its .tool-body. In a shelf
 * with groups it is laid out as a documentation page: the way up to the list, the item's groups
 * (links to their sections of the list), and the links to the items before and after it.
 */
export function itemPage(area, item) {
    const shelf = SHELVES[area];
    const heading = `<h1 class="h4">${escape(item.title)}</h1><p class="lead">${escape(item.description)}</p>`;
    if (shelf.groups === null) {
        return `<nav><a class="button transparent" href="#/${area}"><i>arrow_back</i><span>${escape(shelf.all)}</span></a></nav>
            ${heading}<div class="tool-body"></div>`;
    }
    const groups = shelf.groups.filter((group) => item.groups.includes(group.slug))
        .map((group) => `<a class="chip" href="#/${area}/${group.slug}">${escape(group.title)}</a>`).join("");
    const index = shelf.items.indexOf(item);
    const address = (each) => each && [`#/${area}/${each.slug}`, each.title];
    return `${wayUp(`#/${area}`, shelf.title, item.title)}${heading}
        <nav class="item-groups wrap" aria-label="Groups">${groups}</nav>
        <div class="tool-body"></div>
        ${pager(address(shelf.items[index - 1]), address(shelf.items[index + 1]))}`;
}

/**
 * Draws an item into the page; resolves to what cleans it up, or null. `shown()` says whether
 * the page is still the item's once the module has loaded: if not, it is cleaned up at once. An
 * item with `ask` (a demo) asks first (gate.js), and loads nothing unless the reader chooses to.
 * A planned one (`draft`) has nothing to draw: its page says so.
 */
export async function mountItem(page, item, shown) {
    if (item.draft) {
        page.querySelector(".tool-body").innerHTML = `<p>${COMING}</p><p>This demo is planned, but not built yet.</p>`;
        return null;
    }
    if (item.ask && (!(await askToLoad(page, item)) || !shown())) {
        return null;
    }
    const body = page.querySelector(".tool-body");
    try {
        const cleanup = (await (await item.load()).mount(body)) ?? null;
        if (!shown()) {
            cleanup?.();
            return null;
        }
        return cleanup;
    } catch (error) {
        body.innerHTML = `<p class="note"><i>error</i><span>This page could not start: ${escape(error.message)}</span></p>`;
        return null;
    }
}
