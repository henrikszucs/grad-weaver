// What the router adds to the lessons (#/learn): the overview's list of them, a section per level
// with a card per lesson; and a lesson's frame: the way up to the overview, its level and number,
// the menu of its sections, and the links to the lessons before and after it.

import { addContents, escape, pager, wayUp } from "./pages.js";
import { LESSON_PAGES, LESSONS } from "./routes.js";

// A lesson's number, from 1, in reading order.
const numberOf = (lesson) => LESSON_PAGES.indexOf(lesson) + 1;

const card = (lesson) => `<div class="s12 m6 l4">
    <a class="tool-card" href="#/learn/${lesson.path}"><article class="round wave lesson-card">
        <nav><span class="lesson-number">${numberOf(lesson)}</span><div class="max"></div><i>${lesson.icon}</i></nav>
        <h3 class="h6 small">${escape(lesson.title)}</h3><p>${escape(lesson.description)}</p>
    </article></a>
</div>`;

/**
 * The overview's [data-lesson-list] gets a section per level (its id the level's), with the
 * level's description and a card per lesson; then the page gets its menu of sections.
 */
export function listLessons(page) {
    const list = page.querySelector("[data-lesson-list]");
    if (list === null) {
        return;
    }
    list.innerHTML = LESSONS.map(({ group, id, description, pages }) => {
        const lessons = pages.map(({ slug }) => LESSON_PAGES.find((each) => each.path === slug));
        return `<h2 class="h6" id="${id}">${escape(group)}</h2><p>${escape(description)}</p>`
            + `<div class="grid">${lessons.map(card).join("")}</div>`;
    }).join("");
    addContents(page, "#/learn");
}

/**
 * A lesson gets the way up to the overview, a line with its level and number after its lead, the
 * menu of its sections, and the links to the lessons before and after it.
 */
export function finishLesson(page, lesson) {
    addContents(page, `#/learn/${lesson.path}`);
    const title = page.querySelector("h1");
    if (title === null) {
        return;
    }
    title.insertAdjacentHTML("beforebegin", wayUp("#/learn", "Learn", lesson.title));
    const level = LESSONS.find((each) => each.group === lesson.group);
    const lead = title.nextElementSibling?.classList.contains("lead") ? title.nextElementSibling : title;
    lead.insertAdjacentHTML("afterend", "<nav class=\"lesson-meta wrap\" aria-label=\"Level\">"
        + `<a class="chip" href="#/learn/${level.id}"><i>school</i><span>${escape(level.group)}</span></a>`
        + `<span>Lesson ${numberOf(lesson)} of ${LESSON_PAGES.length}</span></nav>`);
    const index = LESSON_PAGES.indexOf(lesson);
    const address = (each) => each && [`#/learn/${each.path}`, each.title];
    page.insertAdjacentHTML("beforeend", pager(address(LESSON_PAGES[index - 1]), address(LESSON_PAGES[index + 1])));
}
