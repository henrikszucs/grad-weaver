// What the router adds to the news (#/news): the list of posts, a page of them at a time, which
// chips narrow to one kind, and the home page's few newest; and a post's frame: the way up to
// the list, its kind and date, the menu of its sections, and the links to the newer and the
// older post. A list's kind and page are in its address (newsAddress()), so that Back returns
// to the page one left.

import { KINDS, NEWS, dateOf } from "./news.js";
import { addContents, escape, pager, wayUp } from "./pages.js";

// The posts on a page of the list.
export const PER_PAGE = 10;

// What a post is and when: its kind's icon and name, and its date.
const label = (post) => `<span class="post-kind"><i>${KINDS[post.kind].icon}</i><span>${escape(KINDS[post.kind].title)}</span></span>`
    + `<time datetime="${post.date}">${escape(dateOf(post))}</time>`;

// A post in a list, its title a heading of `level`.
const item = (post, level) => `<a class="post-card" href="#/news/${post.slug}" data-kind="${post.kind}"><article class="round wave">
    <div class="post-meta">${label(post)}</div>
    <${level} class="h6 small">${escape(post.title)}</${level}>
    <p>${escape(post.summary)}</p>
</article></a>`;

// The posts of a kind of KINDS, or of every kind (null), newest first.
const postsOf = (kind) => NEWS.filter((post) => kind === null || post.kind === kind);
const lastPage = (kind) => Math.max(1, Math.ceil(postsOf(kind).length / PER_PAGE));

// The address of a page of the list: "#/news", "#/news/page/2", "#/news/release/page/2".
export const newsAddress = (kind, number) => `#/news${kind === null ? "" : `/${kind}`}${number > 1 ? `/page/${number}` : ""}`;

/**
 * What the parts of an address after "news" show of the list: { kind, number }, a kind of KINDS
 * or null for every kind, and the page; { redirect } for a page that is not there (past the last,
 * as after posts were removed) or page 1 by its number; null where they are not the list's (a
 * post's, which never has a kind's slug or "page": tests/website/website.test.js).
 */
export function newsListOf(parts) {
    const kind = parts.length > 0 && Object.hasOwn(KINDS, parts[0]) ? parts[0] : null;
    const rest = kind === null ? parts : parts.slice(1);
    if (rest.length === 0) {
        return { kind, "number": 1 };
    }
    if (rest.length !== 2 || rest[0] !== "page" || !/^\d+$/.test(rest[1])) {
        return null;
    }
    const number = Number(rest[1]);
    const last = lastPage(kind);
    return number >= 2 && number <= last ? { kind, number } : { "redirect": newsAddress(kind, Math.min(Math.max(number, 1), last)) };
}

// The page numbers a list's pager shows: the first, the last and those beside the current one,
// with null where numbers are left out.
function numbersOf(current, last) {
    const shown = [...new Set([1, current - 1, current, current + 1, last])].filter((number) => number >= 1 && number <= last).sort((a, b) => a - b);
    return shown.flatMap((number, index) => (index > 0 && number - shown[index - 1] > 1 ? [null, number] : [number]));
}

// The links to the list's other pages: newer, the numbers, older.
function pagesOf({ kind, number }) {
    const last = lastPage(kind);
    if (last === 1) {
        return "";
    }
    const step = (to, icon, title) => (to >= 1 && to <= last
        ? `<a class="button circle transparent" href="${newsAddress(kind, to)}" title="${title}" aria-label="${title}"><i>${icon}</i></a>`
        : `<button class="circle transparent" disabled aria-label="${title}"><i>${icon}</i></button>`);
    const numbers = numbersOf(number, last).map((each) => {
        if (each === null) {
            return "<span class=\"news-gap\">…</span>";
        }
        return each === number
            ? `<a class="button circle fill" href="${newsAddress(kind, each)}" aria-current="page">${each}</a>`
            : `<a class="button circle border" href="${newsAddress(kind, each)}">${each}</a>`;
    });
    return [step(number - 1, "chevron_left", "Newer posts"), ...numbers, step(number + 1, "chevron_right", "Older posts")].join("");
}

/**
 * The News page's [data-news-list] gets the posts of the page `list` names ({ kind, number },
 * newsListOf()), its [data-news-filter] a chip per kind and one for all, and its
 * [data-news-pages] the links to the other pages; the home page's [data-news-latest] gets the
 * newest three. Where there are none, each says so.
 */
export function listNews(page, list) {
    const latest = page.querySelector("[data-news-latest]");
    if (latest !== null) {
        latest.innerHTML = NEWS.length === 0
            ? "<p class=\"s12 center-align\">No news yet.</p>"
            : NEWS.slice(0, 3).map((post) => `<div class="s12 m12 l4">${item(post, "h3")}</div>`).join("");
    }
    const target = page.querySelector("[data-news-list]");
    if (target === null || list === null) {
        return;
    }
    const posts = postsOf(list.kind).slice((list.number - 1) * PER_PAGE, list.number * PER_PAGE);
    const none = list.kind === null ? "No news yet." : `No ${escape(KINDS[list.kind].title.toLowerCase())} yet.`;
    target.innerHTML = posts.length === 0 ? `<p>${none}</p>` : posts.map((post) => item(post, "h2")).join("");
    const filter = page.querySelector("[data-news-filter]");
    if (filter !== null) {
        const kinds = [[null, "All", "apps"], ...Object.entries(KINDS).map(([kind, { title, icon }]) => [kind, title, icon])];
        filter.innerHTML = kinds.map(([kind, title, icon]) => `<a class="chip${kind === list.kind ? " fill" : ""}" href="${newsAddress(kind, 1)}"${kind === list.kind ? " aria-current=\"page\"" : ""}><i>${icon}</i><span>${escape(title)}</span></a>`).join("");
    }
    const pages = page.querySelector("[data-news-pages]");
    if (pages !== null) {
        pages.innerHTML = pagesOf(list);
    }
}

/**
 * A post gets the way up to the News page, its kind and date under its title, the menu of its
 * sections, and the links to the newer and the older post.
 */
export function finishPost(page, post) {
    addContents(page, `#/news/${post.slug}`);
    const title = page.querySelector("h1");
    if (title === null) {
        return;
    }
    title.insertAdjacentHTML("beforebegin", wayUp("#/news", "News", post.title));
    title.insertAdjacentHTML("afterend", `<div class="post-meta">${label(post)}</div>`);
    const index = NEWS.indexOf(post);
    const address = (each) => each && [`#/news/${each.slug}`, each.title];
    page.insertAdjacentHTML("beforeend", pager(address(NEWS[index - 1]), address(NEWS[index + 1]), ["Newer", "Older"]));
}
