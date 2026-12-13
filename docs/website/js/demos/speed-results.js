// The speed demo's results: a chart of samples per second for training and one for evaluation
// (a bar per library and backend, in the colour of its library, its value written beside it),
// and a table of every number, which is also what "Copy" copies.

import { escape } from "../pages.js";

const NAMES = { "gradweaver": "GradWeaver", "tfjs": "TensorFlow.js", "onnx": "ONNX Runtime Web" };

const milliseconds = (ms) => (ms < 10 ? ms.toFixed(2) : ms < 100 ? ms.toFixed(1) : Math.round(ms).toLocaleString("en-US"));
const perSecond = (ms, batch) => Math.round(1000 * batch / ms).toLocaleString("en-US");

function difference(row) {
    if (row.difference === undefined) {
        return "";
    }
    if (row.difference === 0) {
        return "0";
    }
    return Number.isFinite(row.difference) ? row.difference.toExponential(1) : "not a number";
}

// What a row's cell for a measure says: its number, or why there is none.
function cell(row, key, batch, text) {
    if (row[key] !== undefined) {
        return text(row[key], batch);
    }
    if (key === "training" && row.trains === false) {
        return "cannot train";
    }
    if (key === "training" && row.trainingFailed) {
        return "failed";
    }
    return row.state === "running" ? "…" : "";
}

/** The legend of the libraries: a colour and a name each. */
export function legend() {
    return `<div class="speed-legend" aria-hidden="true">${Object.entries(NAMES).map(([id, name]) => `<span class="speed-key" data-library="${id}"><span class="speed-swatch"></span>${escape(name)}</span>`).join("")}</div>`;
}

// One chart: the rows with that measure, the longest bar the most samples per second.
function chart(title, rows, key, batch, unit) {
    const measured = rows.filter((row) => row[key] !== undefined);
    if (measured.length === 0) {
        return "";
    }
    const best = Math.max(...measured.map((row) => batch / row[key]));
    const bars = measured.map((row) => {
        const share = (batch / row[key]) / best;
        const label = `${NAMES[row.library]}, ${row.label}`;
        const value = `${perSecond(row[key], batch)} samples/s`;
        const tip = `${label}: ${value}, ${milliseconds(row[key])} ms ${unit}`;
        return `<div class="speed-row" title="${escape(tip)}">
            <span class="speed-name">${escape(label)}</span>
            <span class="speed-track"><span class="speed-bar" data-library="${row.library}" style="inline-size: calc((100% - 9rem) * ${share.toFixed(4)})"></span><span class="speed-value">${escape(value)}</span></span>
        </div>`;
    }).join("");
    return `<figure class="speed-chart" role="img" aria-label="${escape(`${title}, in samples per second; the table below has the numbers`)}">
        <figcaption class="small-text">${escape(title)}: samples per second, longer is faster</figcaption>
        ${bars}
    </figure>`;
}

/** The charts and the table of `rows` (see speed.js) for a batch size. */
export function resultsHtml(rows, batch) {
    if (rows.length === 0) {
        return "";
    }
    const charts = chart("Training", rows, "training", batch, "a step") + chart("Evaluation", rows, "evaluation", batch, "a batch");
    const notes = rows.some((row) => row.note !== undefined);
    const body = rows.map((row) => `<tr>
        <td>${escape(NAMES[row.library])}</td>
        <td>${escape(row.label)}</td>
        <td class="number">${cell(row, "training", batch, milliseconds)}</td>
        <td class="number">${cell(row, "training", batch, perSecond)}</td>
        <td class="number">${cell(row, "evaluation", batch, milliseconds)}</td>
        <td class="number">${cell(row, "evaluation", batch, perSecond)}</td>
        <td class="number">${difference(row)}</td>
        ${notes ? `<td>${escape(row.note ?? "")}</td>` : ""}
    </tr>`).join("");
    return `${charts ? legend() + charts : ""}
        <div class="scroll">
            <table class="speed-table">
                <thead><tr>
                    <th>Library</th><th>Backend</th>
                    <th class="number">Training<br>ms a step</th><th class="number">Training<br>samples/s</th>
                    <th class="number">Evaluation<br>ms a batch</th><th class="number">Evaluation<br>samples/s</th>
                    <th class="number">Largest<br>difference</th>${notes ? "<th>Note</th>" : ""}
                </tr></thead>
                <tbody>${body}</tbody>
            </table>
        </div>
        <p class="small-text speed-note">The largest difference is between a library's scores for the
        batch and GradWeaver's on WebAssembly, relative to the largest score. Around 1e-7 is float32's
        rounding alone: the library ran the same network, with the same weights.</p>`;
}

/** The results as plain text, a line per row, with what they were measured on. */
export function resultsText(rows, { model, batch, environment }) {
    const lines = [`${model}, batch ${batch}`, environment, ""];
    lines.push(["Library", "Backend", "Training ms/step", "Training samples/s", "Evaluation ms/batch", "Evaluation samples/s", "Largest difference", "Note"].join("\t"));
    for (const row of rows) {
        lines.push([
            NAMES[row.library], row.label,
            cell(row, "training", batch, milliseconds), cell(row, "training", batch, perSecond),
            cell(row, "evaluation", batch, milliseconds), cell(row, "evaluation", batch, perSecond),
            difference(row), row.note ?? ""
        ].join("\t"));
    }
    return lines.join("\n");
}
