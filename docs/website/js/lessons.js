// What the router adds to the lessons (#/learn/<lesson>): the way up, the group and the lesson's
// place in it, the menu of its sections, and the links to the lessons before and after it; and to a
// project, a lesson with sessions (its subpages), the cards to choose one from.

import { addContents, escape, pager, wayUp } from "./pages.js";
import { LESSON_PAGES, LESSONS } from "./routes.js";

const sessionsOf = (lesson) => LESSON_PAGES.filter((each) => each.parent === lesson);

const card = (session, index) => `<div class="s12 m6 l4">
    <a class="tool-card" href="#/learn/${session.path}"><article class="round wave lesson-card">
        <nav><span class="lesson-number">${index + 1}</span><div class="max"></div><i>${session.icon}</i></nav>
        <h3 class="h6 small">${escape(session.title)}</h3><p>${escape(session.description)}</p>
    </article></a>
</div>`;

// Where a lesson is: its place in its group, or a session's in its project.
function placeOf(lesson) {
    if (lesson.parent !== null) {
        const sessions = sessionsOf(lesson.parent);
        return `Session ${sessions.indexOf(lesson) + 1} of ${sessions.length}`;
    }
    const lessons = LESSON_PAGES.filter((each) => each.group === lesson.group && each.parent === null);
    const sessions = sessionsOf(lesson).length;
    return `Lesson ${lessons.indexOf(lesson) + 1} of ${lessons.length}${sessions === 0 ? "" : `, a project in ${sessions} sessions`}`;
}

/** Finishes a lesson's page, a project's (its [data-session-list]) or a session's. */
export function finishLesson(page, lesson) {
    const sessions = page.querySelector("[data-session-list]");
    if (sessions !== null) {
        sessions.innerHTML = `<div class="grid">${sessionsOf(lesson).map(card).join("")}</div>`;
    }
    addContents(page, `#/learn/${lesson.path}`);
    const title = page.querySelector("h1");
    if (title === null) {
        return;
    }
    const above = lesson.parent === null ? ["#/learn", "Learn"] : [`#/learn/${lesson.parent.path}`, lesson.parent.title];
    title.insertAdjacentHTML("beforebegin", wayUp(...above, lesson.title));
    const group = LESSONS.find((each) => each.group === lesson.group);
    const lead = title.nextElementSibling?.classList.contains("lead") ? title.nextElementSibling : title;
    lead.insertAdjacentHTML("afterend", "<nav class=\"lesson-meta wrap\" aria-label=\"Group\">"
        + `<a class="chip" href="#/learn/${group.id}"><i>school</i><span>${escape(group.group)}</span></a>`
        + `<span>${placeOf(lesson)}</span></nav>`);
    const index = LESSON_PAGES.indexOf(lesson);
    const address = (each) => each && [`#/learn/${each.path}`, each.title];
    page.insertAdjacentHTML("beforeend", pager(address(LESSON_PAGES[index - 1]), address(LESSON_PAGES[index + 1])));
}
