// Moves between the site's pages without loading the page again. The address's hash names the
// page: "#/" the home page; the books (routes.js), "#/docs/<page>" a page of the documentation,
// "#/docs/<page>/<subpage>" one of its subpages, and a section of either after them
// ("#/docs/<page>/<section>", "#/docs/<page>/<subpage>/<section>"), and the same of the lessons,
// "#/learn/<lesson>", after their overview, "#/learn" (and its sections, "#/learn/<level>");
// the news, "#/news" (its pages "#/news/page/<n>", of a kind "#/news/<kind>/page/<n>": posts.js)
// and "#/news/<post>" (news.js); and the shelves: "#/tools", "#/tools/<tool>", "#/demos",
// "#/demos/<demo>" and a section of the demos' page, "#/demos/<group>" (shelves.js). A page's
// content is an HTML fragment in pages/, fetched once and kept; the shell (index.html) stays.
// Hashes work on any static host and in any folder, with no server that maps paths to
// index.html. Each history entry keeps its scroll position, so Back returns to where one was.

import { startAnimations } from "./animations/player.js";
import { startArt } from "./art.js";
import { enhanceCode } from "./code.js";
import { markSide, startNavigation } from "./navigation.js";
import { finishLesson, listLessons } from "./lessons.js";
import { NEWS } from "./news.js";
import { finishDoc, itemPage, listItems, mountItem } from "./pages.js";
import { finishPost, listNews, newsAddress, newsListOf } from "./posts.js";
import { DOC_PAGES, LESSON_PAGES } from "./routes.js";
import { shelfOf } from "./shelves.js";

const SITE = "GradWeaver";
const page = document.getElementById("page");
const loading = document.getElementById("loading");
const fragments = new Map();
// The page shown: { key, cleanup }; null while none is (at the start, after a failure).
let current = null;
let renders = 0;

// The books: their pages, and the title of the page an address of the book alone shows
// (pages/<book>.html), or null where it shows the first page.
const BOOKS = {
    "docs": { "pages": DOC_PAGES, "overview": null },
    "learn": { "pages": LESSON_PAGES, "overview": "Learn" }
};

/**
 * What a hash shows: { key, nav, file, title, section } with what the page is: a book's page
 * (doc, book), a book's overview (overview), the news (news) or a post (post), a shelf's list
 * (shelf) or item (shelf, item); or { redirect }.
 */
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
    if (Object.hasOwn(BOOKS, area)) {
        const { pages, overview } = BOOKS[area];
        if (name === undefined && overview === null) {
            return { "redirect": `#/${area}/${pages[0].path}` };
        }
        // A subpage, else a page; a section may follow either.
        for (const length of [2, 1]) {
            const path = parts.slice(1, 1 + length).join("/");
            const doc = pages.find((each) => each.path === path);
            if (doc && parts.length <= 2 + length) {
                const title = doc.parent === null ? doc.title : `${doc.title} · ${doc.parent.title}`;
                return { "key": `${area}/${path}`, "nav": area, "file": `pages/${area}/${path}.html`, title, doc, "book": area, "section": parts[1 + length] ?? null };
            }
        }
        // The overview, or one of its sections.
        if (overview !== null && parts.length <= 2) {
            return { "key": area, "nav": area, "file": `pages/${area}.html`, "title": overview, "overview": area, "section": name ?? null };
        }
    }
    if (area === "news") {
        // The list, a page of it ({ redirect } for one that is not there), or a post.
        const list = newsListOf(parts.slice(1));
        if (list !== null) {
            return list.redirect ? list : { "key": newsAddress(list.kind, list.number), "nav": "news", "file": "pages/news.html", "title": "News", "news": list, "section": null };
        }
        const post = NEWS.find((each) => each.slug === name);
        if (post && parts.length <= 3) {
            return { "key": `news/${name}`, "nav": "news", "file": `pages/news/${name}.html`, "title": post.title, post, "section": parts[2] ?? null };
        }
    }
    const shelf = shelfOf(area);
    if (shelf !== null && parts.length <= 2) {
        const list = { "key": area, "nav": area, "file": `pages/${area}.html`, "title": shelf.title, "shelf": area, "section": null };
        if (name === undefined) {
            return list;
        }
        const item = shelf.items.find((each) => each.slug === name);
        if (item) {
            return { "key": `${area}/${name}`, "nav": area, "file": null, "title": item.title, "shelf": area, item, "section": null };
        }
        // A shelf with groups: its page's sections, a group's or another.
        if (shelf.groups !== null) {
            return { ...list, "section": name };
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

// The navigation shows where one is: the header's links, the phone's bottom bar, the side's.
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
    page.className = markSide(route) ? "s12 m12 l9" : "s12 m12 l12";
    // The news has no side column: its pages are a column of reading width, in the middle.
    page.classList.toggle("reading", route.nav === "news");
    // The lessons' text fills the column beside theirs, justified (css/learn.css).
    page.classList.toggle("lessons", route.nav === "learn");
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
        if (route.book === "docs") {
            finishDoc(page, route.doc);
        }
        if (route.book === "learn") {
            finishLesson(page, route.doc);
            current.cleanup = startAnimations(page);
        }
        if (route.overview === "learn") {
            listLessons(page);
        }
        if (route.news || route.key === "home") {
            listNews(page, route.news ?? null);
        }
        if (route.key === "home") {
            current.cleanup = startArt(page);
        }
        if (route.post) {
            finishPost(page, route.post);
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
    startNavigation();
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
