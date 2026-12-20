// Graphs: the nodes' features and classes, and the edges as pairs of the nodes' indices.

import { fileBytes } from "./files.mjs";
import { gunzip, readTar, textOf } from "./readers.mjs";

/**
 * Cora (as LINQS publishes it): 2,708 machine-learning papers, each the 1,433 words of a dictionary
 * it holds or not, and its subject of 7, with 5,429 citations among them, in the published order:
 * { classes (the subjects' names, sorted), count, ids (the papers' ids, Int32Array), words
 * (Uint8Array, a row of 1,433 for each paper, 1 where it holds the word), labels (each paper's
 * subject, its index in classes, Uint8Array), cites (Int32Array: pairs of the indices of the cited
 * paper and the citing one) }.
 */
export async function loadCora(options) {
    const files = readTar(gunzip(await fileBytes("cora", "cora.tgz", options)));
    const lines = (name) => textOf(files.get(`cora/${name}`)).split("\n").filter((line) => line.trim() !== "").map((line) => line.trim().split(/\s+/));
    const papers = lines("cora.content");
    const classes = [...new Set(papers.map((paper) => paper.at(-1)))].sort();
    const width = papers[0].length - 2;
    const words = new Uint8Array(papers.length * width);
    papers.forEach((paper, index) => paper.slice(1, -1).forEach((word, column) => {
        words[index * width + column] = Number(word);
    }));
    const ids = Int32Array.from(papers, (paper) => Number(paper[0]));
    const indexOf = new Map([...ids].map((id, index) => [id, index]));
    const cites = Int32Array.from(lines("cora.cites").flatMap(([cited, citing]) => [indexOf.get(Number(cited)), indexOf.get(Number(citing))]));
    return { classes, "count": papers.length, ids, words, "labels": Uint8Array.from(papers, (paper) => classes.indexOf(paper.at(-1))), cites };
}
