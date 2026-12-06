// What the router adds to the pages it shows: the documentation's navigation, a documentation
// page's links to its sections and to the pages before and after it, the list of tools, and a
// tool's page.

import { DOC_PAGES, DOCS } from "./routes.js";
import { TOOLS } from "./tools/index.js";

export const escape = (text) => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/** The links of the documentation's pages, in their groups, for the side navigation and the drawer. */
export function docsNavigation() {
    return DOCS.map((group) => `<div class="docs-group">${escape(group.group)}</div>` + group.pages.map((doc) => `
        <a class="wave" href="#/docs/${doc.slug}" data-slug="${doc.slug}"><i>${doc.icon}</i><span>${escape(doc.title)}</span></a>`).join("")).join("");
}

/** A documentation page gets the links to its sections, and to the pages before and after it. */
export function finishDoc(page, doc) {
    const sections = [...page.querySelectorAll("h2[id]")];
    const title = page.querySelector("h1");
    if (sections.length > 1 && title) {
        const toc = document.createElement("nav");
        toc.className = "toc wrap small-space";
        toc.setAttribute("aria-label", "On this page");
        toc.innerHTML = sections.map((heading) => `<a class="chip" href="#/docs/${doc.slug}/${heading.id}">${escape(heading.textContent)}</a>`).join("");
        const lead = title.nextElementSibling?.classList.contains("lead") ? title.nextElementSibling : title;
        lead.after(toc);
    }
    const index = DOC_PAGES.indexOf(doc);
    const [before, after] = [DOC_PAGES[index - 1], DOC_PAGES[index + 1]];
    const pager = document.createElement("nav");
    pager.className = "doc-pager wrap";
    pager.innerHTML = (before ? `<a class="wave" href="#/docs/${before.slug}"><small>Previous</small><span>${escape(before.title)}</span></a>` : "")
        + (after ? `<a class="wave next" href="#/docs/${after.slug}"><small>Next</small><span>${escape(after.title)}</span></a>` : "");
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
