// The batches of the zoo's networks of tables and ratings: Adult's people (datasets/: adult), their
// numbers standardized by adult.data's means and deviations and each categorical column's values
// numbered (sorted, of both parts), whether their income was above $50,000 their class; and
// MovieLens 100K's ratings (datasets/: movielens-100k), users and films numbered from 0, in u.data's
// order, the stars the value to guess.

import { load } from "../../../datasets/index.mjs";

/** Adult's numeric and categorical columns, in the order the networks take them. */
export const NUMBERS = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"];
export const CATEGORIES = ["workclass", "education", "marital_status", "occupation", "relationship", "race", "sex", "native_country"];

// The arrays of people `rows`: the numbers [count, 6] (standardized by `scales`), each category
// [count, 1] (numbered by `vocabularies`), and the classes [count].
function peopleOf(rows, scales, vocabularies) {
    const numbers = Float32Array.from(rows.flatMap((row) => NUMBERS.map((column, k) => (row[column] - scales[k].mean) / scales[k].deviation)));
    const categories = CATEGORIES.map((column, k) => ({ "values": Int32Array.from(rows, (row) => vocabularies[k].indexOf(row[column])), "shape": [rows.length, 1] }));
    return {
        "x": [{ "values": numbers, "shape": [rows.length, NUMBERS.length] }, ...categories],
        "y": { "values": Int32Array.from(rows, (row) => (row.income === ">50K" ? 1 : 0)), "shape": [rows.length] }
    };
}

/**
 * Adult's batches (modelTest()'s data) and its vocabularies' sizes: predict, `predict` people of
 * adult.test; step, `batch` of adult.data's first; run, `run` batches of those after.
 */
export async function adultBatches({ predict, batch, run }) {
    const { rows, testRows } = await load("adult", { "download": false });
    const scales = NUMBERS.map((column) => {
        const values = rows.map((row) => row[column]);
        const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
        return { mean, "deviation": Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length) };
    });
    const vocabularies = CATEGORIES.map((column) => [...new Set([...rows, ...testRows].map((row) => String(row[column])))].sort());
    const people = (part, from, to) => peopleOf(part.slice(from, to), scales, vocabularies.map((words) => words.map((word) => (Number.isNaN(Number(word)) ? word : Number(word)))));
    return {
        "batches": { "predict": { "x": people(testRows, 0, predict).x }, "step": people(rows, 0, batch), "run": people(rows, batch, batch * (run + 1)) },
        "vocabularies": vocabularies.map((words) => words.length)
    };
}

/**
 * MovieLens 100K's batches (modelTest()'s data) and its numbers of users and items: predict,
 * `predict` ratings from the end; step, `batch` from the start; run, `run` batches after those.
 */
export async function movielensBatches({ predict, batch, run }) {
    const { users, items, ratings } = await load("movielens-100k", { "download": false });
    const count = ratings.length / 4;
    const part = (from, to) => ({
        "x": [
            { "values": Int32Array.from({ "length": to - from }, (_, k) => ratings[4 * (from + k)] - 1), "shape": [to - from, 1] },
            { "values": Int32Array.from({ "length": to - from }, (_, k) => ratings[4 * (from + k) + 1] - 1), "shape": [to - from, 1] }
        ],
        "y": { "values": Float32Array.from({ "length": to - from }, (_, k) => ratings[4 * (from + k) + 2]), "shape": [to - from, 1] }
    });
    return { "batches": { "predict": { "x": part(count - predict, count).x }, "step": part(0, batch), "run": part(batch, batch * (run + 1)) }, users, items };
}
