"""transformers' beam search for the zoo (zoo.py; docs/plans/done/2026-12-30-beam-search.md, step 5):
the loop of transformers 5.27.1's GenerationMixin._beam_search over a model's scores of the next
token, batch 1, each decision by transformers' own helpers, the model run on the whole sequences at
each step. It searches for a model that generate() does not take (the translator), and it records
the reference's search, so that a search in another arithmetic that parts from it is told a
near-tie from a fault (harness/agreement.js): after each step, the running beams and the finished
candidates (their tokens after the prompt, without the stop token), and how near the step's
closest decision came (`closeness`, a difference of two candidates' sums of log-probabilities;
None where the step decided nothing by a comparison), and `final`, that of the best finished
candidate and the second. A decision's margin in scores divided by a length (with a length
penalty) is given as the difference of the sums, which is what another arithmetic moves."""

import torch
from transformers.generation.utils import GenerationMixin

# The score of no candidate (transformers' -1e9); a score below half of it is that.
NONE = -1.0e9


class Helpers(GenerationMixin):
    """transformers' helpers of beam search, which need no model."""


HELPERS = Helpers()


def tokens_of(row, stops):
    """A sequence's tokens without the first stop token and what follows it, as a list."""
    tokens = row.tolist()
    return next((tokens[:index] for index, token in enumerate(tokens) if token in stops), tokens)


def lengths_of(indices):
    """The finished candidates' lengths after the prompt, from their beam indices (-1 where none)."""
    return (indices[0] >= 0).sum(dim=-1).tolist()


def apart(margin, lengths, penalty):
    """A margin between scores divided by lengths to the power of `penalty`, as one between sums:
    divided by the largest of what divides an error in a sum."""
    return float(margin) / max(length ** -penalty for length in lengths)


def margins_of(sums, cur, start, most, stops, beams, keep, state, penalty, early_stopping):
    """The margins of a step's decisions (as sums, apart()): which candidates run on, which are
    offered to the finished ones (the first `beams` of those that end), and which of those and the
    finished ones are kept; `state` the finished candidates' scores and lengths and the early stop
    heuristic's verdict before the step."""
    scores, ends = torch.topk(sums[0], keep + 1)
    scores = scores.double()
    vocabulary = sums.shape[1] // beams
    hits = [(cur + 1 >= most) or int(index) % vocabulary in stops for index in ends]
    margins = []
    if not all(hits[:keep]):
        open_ = [index for index, hit in enumerate(hits) if not hit]
        margins.append(scores[open_[beams - 1]] - scores[open_[beams]] if len(open_) > beams else scores[keep - 1] - scores[keep])
    offers = bool(state["unsatisfied"]) and not (state["full"] and early_stopping is True)
    if offers and (hits[beams - 1] or hits[beams]):
        margins.append(scores[beams - 1] - scores[beams])
    if offers:
        length = cur + 1 - start
        offered = [(float(scores[index]) / length ** penalty, length) for index in range(beams) if hits[index]]
        merged = sorted(state["finished"] + offered, reverse=True)
        if len(merged) > beams:
            margins.append(apart(merged[beams - 1][0] - merged[beams][0], [merged[beams - 1][1], merged[beams][1]], penalty))
    return margins


def beam_search(scores_of, prompt, length, beams, stops, penalty=1.0, early_stopping=False, trace=False):
    """transformers' beam search after `prompt` [1, steps]: `scores_of(sequences)` gives the scores
    of each sequence's next token [rows, tokens] of sequences [rows, steps]; `stops` the tokens that
    end a text (EOS, also the padding after one). Gives the best finished candidate's tokens after
    the prompt, without its stop token; with `trace`, also the record of the search and the finished
    candidates' whole tokens (their stop tokens too), the best first: (tokens, record, candidates)."""
    device = prompt.device
    start = cur = prompt.shape[1]
    most = start + length
    keep = max(2, 1 + len(stops)) * beams
    eos = torch.tensor(stops, device=device)
    running = torch.full((1, beams, most), stops[0], dtype=torch.int64, device=device)
    running[:, :, :start] = prompt
    sequences = running.clone()
    running_scores = torch.zeros((1, beams), dtype=torch.float, device=device)
    running_scores[:, 1:] = NONE
    scores = torch.full((1, beams), NONE, dtype=torch.float, device=device)
    finished = torch.zeros((1, beams), dtype=torch.bool, device=device)
    unsatisfied = torch.ones((1, 1), dtype=torch.bool, device=device)
    running_indices = torch.full((1, beams, length), -1, dtype=torch.int32, device=device)
    indices = running_indices.clone()
    record = {"running": [], "finished": [], "closeness": []}
    while True:
        log_probs = torch.log_softmax(scores_of(running[0, :, :cur]).to(torch.float32), dim=-1)
        sums = (log_probs[None] + running_scores[:, :, None]).reshape(1, -1)
        if trace:
            real = [(float(score), length) for score, length in zip(scores[0].tolist(), lengths_of(indices)) if score > NONE / 2]
            state = {"finished": real, "full": bool(finished.all()), "unsatisfied": bool(unsatisfied.all())}
            margins = margins_of(sums, cur, start, most, stops, beams, keep, state, penalty, early_stopping)
        topk_scores, topk_sequences, topk_indices = HELPERS._get_top_k_continuations(
            accumulated_log_probs=sums, running_sequences=running, running_beam_indices=running_indices, cur_len=cur,
            decoder_prompt_len=start, do_sample=False, beams_to_keep=keep, num_beams=beams, batch_size=1)
        # transformers' stopping criteria: the length reached, or a stop token written.
        hits = (cur + 1 >= most) | torch.isin(topk_sequences[:, :, cur], eos)
        running, running_scores, running_indices = HELPERS._get_running_beams_for_next_iteration(
            topk_log_probs=topk_scores, topk_running_sequences=topk_sequences, topk_running_beam_indices=topk_indices,
            next_token_hits_stopping_criteria=hits, num_beams=beams)
        sequences, scores, indices, finished = HELPERS._update_finished_beams(
            sequences=sequences, topk_running_sequences=topk_sequences, beam_scores=scores, topk_log_probs=topk_scores,
            beam_indices=indices, topk_running_beam_indices=topk_indices, is_early_stop_heuristic_unsatisfied=unsatisfied,
            is_sent_finished=finished, next_token_hits_stopping_criteria=hits, top_num_beam_mask=torch.arange(keep, device=device) < beams,
            num_beams=beams, cur_len=cur, decoder_prompt_len=start, length_penalty=penalty, early_stopping=early_stopping)
        cur += 1
        consulted = bool(unsatisfied.all())
        unsatisfied = HELPERS._check_early_stop_heuristic(
            is_early_stop_heuristic_unsatisfied=unsatisfied, running_beam_scores=running_scores, beam_scores=scores,
            is_sent_finished=finished, cur_len=cur, max_length=most, decoder_prompt_len=start, early_stopping=early_stopping,
            length_penalty=penalty)
        if trace:
            lengths = lengths_of(indices)
            if consulted and bool(finished.all()):
                # The heuristic: the best running sum over its length against the worst finished score.
                hypothetical = most - start if early_stopping == "never" and penalty > 0 else cur - start
                worst = int(scores[0].argmin())
                margin = abs(float(running_scores[0, 0]) / hypothetical ** penalty - float(scores[0, worst]))
                margins.append(apart(margin, [hypothetical, lengths[worst]], penalty))
            record["running"].append([tokens_of(row[start:cur], stops) for row, score in zip(running[0], running_scores[0]) if score > NONE / 2])
            record["finished"].append([tokens_of(row[start:start + size], stops) for row, size, score in zip(sequences[0], lengths, scores[0]) if score > NONE / 2])
            record["closeness"].append(min((float(margin) for margin in margins), default=None))
        if not HELPERS._beam_search_has_unfinished_sequences(unsatisfied, finished, hits, early_stopping):
            break
    lengths = lengths_of(indices)
    best = tokens_of(sequences[0, 0, start:start + lengths[0]], stops)
    if not trace:
        return best
    real = [index for index in range(beams) if float(scores[0, index]) > NONE / 2]
    candidates = [sequences[0, index, start:start + lengths[index]].tolist() for index in real]
    record["final"] = apart(float(scores[0, 0] - scores[0, 1]), lengths[:2], penalty) if len(real) > 1 else None
    return best, record, candidates


def sums_along(model, given, at, candidates):
    """Each candidate's sums of log-probabilities after the prompt `given[at]` (the model's other
    inputs `given` as they are), token by token, added in float32 as the search adds them."""
    prompt = given[at]
    start = prompt.shape[1]
    along = []
    for tokens in candidates:
        text = torch.cat([prompt, torch.tensor([tokens], device=prompt.device, dtype=prompt.dtype)], dim=1)
        scores = model(*[text if index == at else each for index, each in enumerate(given)])[0, start - 1:start - 1 + len(tokens)]
        steps = torch.arange(len(tokens), device=prompt.device)
        chosen = torch.log_softmax(scores.to(torch.float32), dim=-1)[steps, torch.tensor(tokens, device=prompt.device)]
        total = torch.zeros((), dtype=torch.float32, device=prompt.device)
        sums = []
        for value in chosen:
            total = total + value
            sums.append(float(total))
        along.append(sums)
    return along


def searched_by(model, given, at, generate, reference):
    """What the zoo compares of a model's beam search (zoo.py's compare(), within its no_grad and
    autocast), the model's search(*given, length, beams, stops, trace): `searched`, the best's tokens
    after the prompt `given[at]`; `searchedAlong`, the sums along the reference's finished candidates
    (sums_along()); and of the reference itself (`reference` None) its `trace` and `candidates`."""
    stops = generate["stop"] if isinstance(generate["stop"], list) else [generate["stop"]]
    found = model.search(*given, generate["length"], generate["beams"], stops, trace=reference is None)
    results = {"searched": found} if reference is not None else {"searched": found[0], "trace": found[1], "candidates": found[2]}
    results["searchedAlong"] = sums_along(model, given, at, results["candidates"] if reference is None else reference["candidates"])
    return results
