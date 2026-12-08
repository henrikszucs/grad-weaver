// What the router adds to the news (#/news): the list of posts, which chips filter by kind, and
// the home page's few newest; and a post's frame: the way up to the list, its kind and date, the
// menu of its sections, and the links to the newer and the older post.

import { KINDS, NEWS, dateOf } from "./news.js";
import { addContents, escape, pager, wayUp } from "./pages.js";

// What a post is and when: its kind's icon and name, and its date.
const label = (post) => `<span class="post-kind"><i>${KINDS[post.kind].icon}</i><span>${escape(KINDS[post.kind].title)}</span></span>`
    + `<time datetime="${post.date}">${escape(dateOf(post))}</time>`;

// A post in a list, its title a heading of `level`.
const item = (post, level) => `<a class="post-card" href="#/news/${post.slug}" data-kind="${post.kind}"><article class="round wave">
    <div class="post-meta">${label(post)}</div>
    <${level} class="h6 small">${escape(post.title)}</${level}>
    <p>${escape(post.summary)}</p>
</article></a>`;

/**
 * The News page's [data-news-list] gets every post, with chips in its [data-news-filter] that
 * show one kind or all; the home page's [data-news-latest] gets the newest three.
 */
export function listNews(page) {
    const latest = page.querySelector("[data-news-latest]");
    if (latest !== null) {
        latest.innerHTML = NEWS.slice(0, 3).map((post) => `<div class="s12 m12 l4">${item(post, "h3")}</div>`).join("");
    }
    const list = page.querySelector("[data-news-list]");
    const filter = page.querySelector("[data-news-filter]");
    if (list === null) {
        return;
    }
    list.innerHTML = NEWS.map((post) => item(post, "h2")).join("");
    if (filter === null) {
        return;
    }
    const kinds = [["", "All", "apps"], ...Object.entries(KINDS).map(([kind, { title, icon }]) => [kind, title, icon])];
    filter.innerHTML = kinds.map(([kind, title, icon]) => `<button class="chip${kind === "" ? " fill" : ""}" data-kind="${kind}" aria-pressed="${kind === ""}"><i>${icon}</i><span>${escape(title)}</span></button>`).join("");
    filter.addEventListener("click", (event) => {
        const chosen = event.target.closest("button[data-kind]");
        if (chosen === null) {
            return;
        }
        for (const chip of filter.querySelectorAll("button")) {
            chip.classList.toggle("fill", chip === chosen);
            chip.setAttribute("aria-pressed", String(chip === chosen));
        }
        for (const post of list.querySelectorAll(".post-card")) {
            post.hidden = chosen.dataset.kind !== "" && post.dataset.kind !== chosen.dataset.kind;
        }
    });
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
