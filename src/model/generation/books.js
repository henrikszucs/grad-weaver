// The books of beam search (beams.js), as transformers 5.27.1 keeps them: per prompt, the running
// beams and the finished sequences, each with its score, and whether the best that could still
// come may beat the worst finished (`_get_running_beams_for_next_iteration`,
// `_update_finished_beams`, `_check_early_stop_heuristic` and
// `_beam_search_has_unfinished_sequences`). Its float32 arithmetic is written through Math.fround,
// which rounds each sum and quotient as float32 does; torch.topk's ties go by place.

// transformers' score of what cannot be chosen: -1e9, a float32 exactly.
export const NONE = -1e9;
const f = Math.fround;

// The places of the `count` best of `scores`, best first, ties by place.
const best = (scores, count) => scores.map((_, index) => index).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, count);

/**
 * The books of `prompts` prompts with `beams` beams each, before the first step: the running
 * beams ({ score, tokens, beam: the row it came from }), the first alone at 0; the finished
 * ({ score, tokens, done }), none yet; and `open`, whether the finished may still improve.
 */
export function booksOf(prompts, beams) {
    return Array.from({ "length": prompts }, () => ({
        "running": Array.from({ "length": beams }, (_, beam) => ({ "score": beam === 0 ? 0 : NONE, "tokens": [], beam })),
        "finished": Array.from({ "length": beams }, () => ({ "score": NONE, "tokens": [], "done": false })),
        "open": true
    }));
}

/**
 * One step of a prompt's books, with `picks` its best candidates ({ value, beam, token }, in
 * order) after `generated` tokens: the running beams of the next step, the finished, and whether
 * those may still improve. Returns which candidates ended, at a stop token or at `length`.
 */
export function advance(book, picks, { beams, stops, length, lengthPenalty, earlyStopping, generated }) {
    const hits = picks.map(({ token }) => generated + 1 >= length || stops.has(token));
    const sequence = ({ beam, token }) => [...book.running[beam].tokens, token];
    // The best that did not end go on.
    const going = picks.map(({ value }, index) => (hits[index] ? f(value + NONE) : value));
    const running = best(going, beams).map((index) => ({ "score": going[index], "tokens": sequence(picks[index]), "beam": picks[index].beam }));
    // Of the first `beams`, those that ended are offered to the finished at their score over the
    // length's penalty, the others NONE lower; so are all where the finished cannot improve, or
    // are full with `earlyStopping` true.
    const penalty = f((generated + 1) ** lengthPenalty);
    const full = earlyStopping === true && book.finished.every(({ done }) => done);
    const offered = picks.map((pick, index) => {
        const done = hits[index] && index < beams;
        let score = f(pick.value / penalty);
        score = full ? f(score + NONE) : score;
        score = book.open ? score : f(score + NONE);
        score = done ? score : f(score + NONE);
        return { score, "tokens": sequence(pick), done };
    });
    const merged = [...book.finished, ...offered];
    book.finished = best(merged.map(({ score }) => score), beams).map((index) => merged[index]);
    book.running = running;
    // Whether the best running beam, at the best length it could reach, may beat the worst
    // finished (every place of the finished not yet done counting as NONE).
    const reach = earlyStopping === "never" && lengthPenalty > 0 ? length : generated + 1;
    const possible = f(running[0].score / f(reach ** lengthPenalty));
    const worst = Math.min(...book.finished.map(({ score }) => score));
    book.open &&= book.finished.some(({ done }) => possible > (done ? worst : NONE));
    return hits;
}

/**
 * Whether beam search goes on after a step whose candidates ended where `hits` says (an array a
 * prompt): while some prompt's finished may improve, not every prompt's are full with
 * `earlyStopping` true, and some candidate did not end.
 */
export function goesOn(books, hits, earlyStopping) {
    const full = earlyStopping === true && books.every(({ finished }) => finished.every(({ done }) => done));
    return books.some(({ open }) => open) && !full && !hits.flat().every(Boolean);
}
