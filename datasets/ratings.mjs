// Ratings: users' ratings of items, as recommenders learn them.

import { fileBytes } from "./files.mjs";
import { readZip, textOf } from "./readers.mjs";

/**
 * MovieLens 100K (GroupLens): 100,000 ratings, of 1 to 5 stars, by 943 users of 1,682 films:
 * { users, items, ratings (Int32Array of [user, item, rating, timestamp] one after another, users
 * and items numbered from 1 as published), in u.data's order }.
 */
export async function loadMovielens100k(options) {
    const files = readZip(await fileBytes("movielens-100k", "ml-100k.zip", options));
    const lines = textOf(files.get("ml-100k/u.data")).split("\n").filter((line) => line.trim() !== "");
    const ratings = Int32Array.from(lines.flatMap((line) => line.trim().split(/\s+/).map(Number)));
    let [users, items] = [0, 0];
    for (let k = 0; k < ratings.length; k += 4) {
        users = Math.max(users, ratings[k]);
        items = Math.max(items, ratings[k + 1]);
    }
    return { users, items, ratings };
}
