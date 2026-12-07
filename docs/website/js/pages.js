// What the router adds to the pages it shows: the documentation's navigation (its groups and
// submenus fold), a documentation page's menu of its sections, the way up from a subpage, the
// links to the pages before and after it, the list of tools, and a tool's page.

import { DOC_PAGES, DOCS } from "./routes.js";
import { TOOLS } from "./tools/index.js";

export const escape = (text) => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const CHEVRON = "<i class=\"chevron\">expand_more</i>";

const docLink = (doc) => `<a class="wave" href="#/docs/${doc.path}" data-path="${doc.path}">${doc.icon === null ? "" : `<i>${doc.icon}</i>`}<span>${escape(doc.title)}</span></a>`;

/**
 * The links of the documentation's pages, for the side navigation and the drawer: each group
 * folds (open at first), and a page with subpages has a submenu of them, folded at first. The
 * router opens the group and the submenu of the page shown.
 */
export function docsNavigation() {
    return DOCS.map(({ group, pages }) => {
        const entries = pages.map(({ slug }) => {
            const page = DOC_PAGES.find((doc) => doc.path === slug);
            const children = DOC_PAGES.filter((doc) => doc.parent === page);
            if (children.length === 0) {
                return docLink(page);
            }
            return `<div class="docs-parent">${docLink(page)}<details class="docs-sub" data-parent="${page.path}">`
                + `<summary class="circle" aria-label="The pages of ${escape(page.title)}" title="The pages of ${escape(page.title)}">${CHEVRON}</summary>`
                + `<div class="docs-children">${children.map(docLink).join("")}</div></details></div>`;
        }).join("");
        return `<details class="docs-group" open><summary>${escape(group)}${CHEVRON}</summary><div class="docs-pages">${entries}</div></details>`;
    }).join("");
}

/**
 * A documentation page gets a menu of its sections (folded at first), a subpage the way up to
 * its page, and every page the links to the pages before and after it.
 */
export function finishDoc(page, doc) {
    const sections = [...page.querySelectorAll("h2[id]")];
    const title = page.querySelector("h1");
    if (sections.length > 1 && title) {
        const toc = document.createElement("details");
        toc.className = "toc";
        toc.innerHTML = `<summary><i>toc</i><span class="max">On this page</span>${CHEVRON}</summary>`
            + `<nav aria-label="On this page">${sections.map((heading) => `<a class="wave" href="#/docs/${doc.path}/${heading.id}">${escape(heading.textContent)}</a>`).join("")}</nav>`;
        const lead = title.nextElementSibling?.classList.contains("lead") ? title.nextElementSibling : title;
        lead.after(toc);
    }
    if (doc.parent !== null && title) {
        const up = document.createElement("nav");
        up.className = "doc-up";
        up.setAttribute("aria-label", "Up");
        up.innerHTML = `<a class="link" href="#/docs/${doc.parent.path}">${escape(doc.parent.title)}</a><i>chevron_right</i><span>${escape(doc.title)}</span>`;
        title.before(up);
    }
    const index = DOC_PAGES.indexOf(doc);
    const [before, after] = [DOC_PAGES[index - 1], DOC_PAGES[index + 1]];
    const pager = document.createElement("nav");
    pager.className = "doc-pager wrap";
    pager.innerHTML = (before ? `<a class="wave" href="#/docs/${before.path}"><small>Previous</small><span>${escape(before.title)}</span></a>` : "")
        + (after ? `<a class="wave next" href="#/docs/${after.path}"><small>Next</small><span>${escape(after.title)}</span></a>` : "");
    page.append(pager);
}

/** The Tools page lists the tools, or says that there are none yet. */
export function listTools(page) {
    const list = page.querySelector("[data-tool-list]");
    const empty = page.querySelector("[data-tool-empty]");
    if (list === null) {
        return;
    }
    list.innerHTML = TOOLS.map((tool) => `<div class="s12 m6 l4">
        <a class="tool-card" href="#/tools/${tool.slug}"><article class="round wave">
            <i class="large">${tool.icon}</i><h2 class="h6">${escape(tool.title)}</h2><p>${escape(tool.description)}</p>
        </article></a>
    </div>`).join("");
    if (empty !== null) {
        empty.hidden = TOOLS.length > 0;
    }
}

/** A tool's page, before the tool is drawn into its .tool-body. */
export function toolPage(tool) {
    return `<nav><a class="button transparent" href="#/tools"><i>arrow_back</i><span>All tools</span></a></nav>
        <h1 class="h4">${escape(tool.title)}</h1>
        <p class="lead">${escape(tool.description)}</p>
        <div class="tool-body"></div>`;
}

/**
 * Draws a tool into the page; resolves to what cleans it up, or null. `shown()` says whether the
 * page is still the tool's once the module has loaded: if not, the tool is cleaned up at once.
 */
export async function mountTool(page, tool, shown) {
    const body = page.querySelector(".tool-body");
    try {
        const cleanup = (await (await tool.load()).mount(body)) ?? null;
        if (!shown()) {
            cleanup?.();
            return null;
        }
        return cleanup;
    } catch (error) {
        body.innerHTML = `<p class="note"><i>error</i><span>The tool could not start: ${escape(error.message)}</span></p>`;
        return null;
    }
}
