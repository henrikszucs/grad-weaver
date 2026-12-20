// Series: tables whose rows are moments, one after another.

import { fileBytes } from "./files.mjs";
import { readRows, readZip, tableOf, textOf } from "./readers.mjs";

/**
 * Beijing's air at the US embassy, hour by hour from 2010 to 2014 (43,824 hours), as a table
 * ({ columns, rows }) of the published columns: No, year, month, day, hour, pm2.5 (µg/m³, null
 * for the hours it was not measured), DEWP (the dew point, °C), TEMP (°C), PRES (hPa), cbwd (the
 * wind's direction: NE, NW, SE or cv, calm and variable), Iws (the wind's speed, m/s, added up
 * over the hours of one direction), Is and Ir (the hours of snow and of rain so far).
 */
export async function loadBeijingPm25(options) {
    const files = readZip(await fileBytes("beijing-pm25", "beijing+pm2+5+data.zip", options));
    const data = files.get("PRSA_data_2010.1.1-2014.12.31.csv");
    if (!data) {
        throw new Error("The Beijing PM2.5 archive has no PRSA_data_2010.1.1-2014.12.31.csv.");
    }
    const [header, ...rows] = readRows(textOf(data));
    return tableOf(header.map((name) => name.trim()), rows);
}
