// Moves between the site's pages without loading the page again. The address's hash names the
// page: "#/" the home page, "#/docs/<page>" a page of the documentation, "#/docs/<page>/<subpage>"
// one of its subpages, and a section of either after them ("#/docs/<page>/<section>",
// "#/docs/<page>/<subpage>/<section>"), and the shelves: "#/tools", "#/tools/<tool>", "#/demos"
// and "#/demos/<demo>" (shelves.js). A page's content
// is an HTML fragment in pages/, fetched once and kept; the shell around it (index.html) stays.
// Hashes work on any static host and in any folder, with no server that maps paths to
// index.html. Each history entry keeps its scroll position, so Back returns to where one was.

import { enhanceCode } from "./code.js";
import { docsNavigation, finishDoc, itemPage, listItems, mountItem } from "./pages.js";
import { DOC_PAGES } from "./routes.js";
import { shelfOf } from "./shelves.js";

const SITE = "GradWeaver";
const page = document.getElementById("page");
const side = document.getElementById("docs-side");
const menu = document.getElementById("docs-menu");
const drawer = document.getElementById("docs-drawer");
const loading = document.getElementById("loading");
const fragments = new Map();
// The page shown: { key, cleanup }; null while none is (at the start, after a failure).
let current = null;
let renders = 0;

/** What a hash shows: { key, nav, file, title, doc?, shelf?, item?, section } or { redirect }. */
export function routeOf(hash) {
    let parts;
    try {
        parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
    } catch {
        parts = [null];
    }
    const [area, name, section = null] = parts;
    if (parts.length === 0) {
        return { "key": "home", "nav": "home", "file": "pages/home.html", "title": null, section };
    }
    if (area === "docs") {
        if (name === undefined) {
            return { "redirect": `#/docs/${DOC_PAGES[0].path}` };
        }
        // A subpage, else a page; a section may follow either.
        for (const length of [2, 1]) {
            const path = parts.slice(1, 1 + length).join("/");
            const doc = DOC_PAGES.find((each) => each.path === path);
            if (doc && parts.length <= 2 + length) {
                const title = doc.parent === null ? doc.title : `${doc.title} · ${doc.parent.title}`;
                return { "key": `docs/${path}`, "nav": "docs", "file": `pages/docs/${path}.html`, title, doc, "section": parts[1 + length] ?? null };
            }
        }
    }
    const shelf = shelfOf(area);
    if (shelf !== null && parts.length <= 2) {
        if (name === undefined) {
            return { "key": area, "nav": area, "file": `pages/${area}.html`, "title": shelf.title, "shelf": area, "section": null };
        }
        const item = shelf.items.find((each) => each.slug === name);
        if (item) {
            return { "key": `${area}/${name}`, "nav": area, "file": null, "title": item.title, "shelf": area, item, "section": null };
        }
    }
    return { "key": "missing", "nav": null, "file": "pages/not-found.html", "title": "Page not found", "section": null };
}

function fragment(file) {
    if (!fragments.has(file)) {
        const text = fetch(file).then((response) => {
            if (!response.ok) {
                throw new Error(`${file}: ${response.status}`);
            }
            return response.text();
        });
        // A failure is not kept: the next visit asks again.
        text.catch(() => fragments.delete(file));
        fragments.set(file, text);
    }
    return fragments.get(file);
}

function failure() {
    const reason = navigator.onLine
        ? "The server did not answer as expected."
        : "You are offline, and this page has not been saved for offline use yet.";
    return `<div class="center-align large-padding">
        <i class="extra">cloud_off</i>
        <h1 class="h5">This page could not be loaded</h1>
        <p>${reason}</p>
        <button data-retry><i>refresh</i><span>Try again</span></button>
    </div>`;
}

// The navigation shows where one is: the header's links, the phone's bottom bar, the docs' list.
function markNavigation(route) {
    for (const link of document.querySelectorAll("[data-nav]")) {
        const here = link.dataset.nav === route.nav;
        if (link.closest(".top-links") === null) {
            link.classList.toggle("active", here);
        } else {
            // The header's links are buttons: the one of this page is tonal, the others plain.
            link.classList.toggle("fill", here);
            link.classList.toggle("transparent", !here);
        }
        if (here) {
            link.setAttribute("aria-current", "page");
        } else {
            link.removeAttribute("aria-current");
        }
    }
    // The page shown, and the page whose subpage it is; their group and submenu open.
    const path = route.doc?.path;
    const parent = route.doc?.parent?.path;
    for (const link of document.querySelectorAll(".docs-nav a[data-path]")) {
        link.classList.toggle("active", link.dataset.path === path);
        link.classList.toggle("within", link.dataset.path === parent);
        if (link.dataset.path === path) {
            link.setAttribute("aria-current", "page");
            link.closest(".docs-group").open = true;
        } else {
            link.removeAttribute("aria-current");
        }
    }
    for (const submenu of document.querySelectorAll(".docs-nav .docs-sub")) {
        if (submenu.dataset.parent === (parent ?? path)) {
            submenu.open = true;
        }
    }
    const docs = route.nav === "docs";
    side.hidden = !docs;
    menu.hidden = !docs;
    page.className = docs ? "s12 m12 l9" : "s12 m12 l12";
    if (drawer.open) {
        globalThis.ui?.("#docs-drawer");
    }
}

function reveal(section, smooth) {
    const target = section === null ? null : page.querySelector(`#${CSS.escape(section)}`);
    if (target !== null) {
        target.scrollIntoView({ "behavior": smooth ? "smooth" : "auto" });
    } else {
        window.scrollTo(0, history.state?.scroll ?? 0);
    }
}

async function render() {
    const route = routeOf(location.hash);
    if (route.redirect) {
        location.replace(route.redirect);
        return;
    }
    if (current?.key === route.key) {
        reveal(route.section, true);
        return;
    }
    const token = ++renders;
    const first = current === null && token === 1;
    markNavigation(route);
    const timer = setTimeout(() => {
        loading.hidden = false;
    }, 150);
    let content = null;
    try {
        content = route.file === null ? itemPage(route.shelf, route.item) : await fragment(route.file);
    } catch {
        content = null;
    } finally {
        clearTimeout(timer);
        if (token === renders) {
            loading.hidden = true;
        }
    }
    if (token !== renders) {
        return;
    }
    current?.cleanup?.();
    current = content === null ? null : { "key": route.key, "cleanup": null };
    page.innerHTML = content ?? failure();
    document.title = route.title === null ? `${SITE}: neural networks on any hardware` : `${route.title} · ${SITE}`;
    if (content !== null) {
        if (route.doc) {
            finishDoc(page, route.doc);
        }
        if (route.shelf && !route.item) {
            listItems(page, route.shelf);
        }
        for (const link of page.querySelectorAll("a[href^=\"http\"]")) {
            link.target = "_blank";
            link.rel = "noopener";
        }
        enhanceCode(page);
    }
    reveal(route.section, false);
    if (!first) {
        page.focus({ "preventScroll": true });
    }
    if (route.item && content !== null) {
        const cleanup = await mountItem(page, route.item, () => token === renders);
        if (current !== null && token === renders) {
            current.cleanup = cleanup;
        }
    }
}

export function startRouter() {
    for (const nav of document.querySelectorAll(".docs-nav")) {
        nav.innerHTML = docsNavigation();
    }
    history.scrollRestoration = "manual";
    let saving = 0;
    addEventListener("scroll", () => {
        clearTimeout(saving);
        saving = setTimeout(() => history.replaceState({ ...history.state, "scroll": scrollY }, ""), 200);
    }, { "passive": true });
    page.addEventListener("click", (event) => {
        if (event.target.closest("[data-retry]")) {
            current = null;
            render();
        }
    });
    addEventListener("hashchange", render);
    render();
}
