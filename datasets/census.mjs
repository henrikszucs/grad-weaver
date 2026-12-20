// The census's tables: Adult (UCI), a person a row.

import { fileBytes } from "./files.mjs";
import { readRows, readZip, tableOf, textOf } from "./readers.mjs";

const COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"];

/**
 * Adult (UCI): people of the 1994 US census, whether their income was above $50,000: a table
 * { columns, rows (32,561 rows of adult.data), testRows (16,281 of adult.test) }, each row of the
 * columns: age, workclass, fnlwgt, education, education_num, marital_status, occupation,
 * relationship, race, sex, capital_gain, capital_loss, hours_per_week, native_country (numbers or
 * texts, "?" where unknown, as published) and income ("<=50K" or ">50K"; the test's without its
 * trailing dot).
 */
export async function loadAdult(options) {
    const files = readZip(await fileBytes("adult", "adult.zip", options));
    const rows = (name) => readRows(textOf(files.get(name))).filter((row) => row.length === COLUMNS.length).map((row) => row.map((value) => value.trim().replace(/\.$/, "")));
    return { "columns": COLUMNS, "rows": tableOf(COLUMNS, rows("adult.data")).rows, "testRows": tableOf(COLUMNS, rows("adult.test")).rows };
}
