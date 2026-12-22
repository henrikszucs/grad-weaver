// The average and the middle value ("Looking at data"): the price of one flat grows, the average
// runs after it, and the middle value does not move.

import { circle, label, line, mix, number, text } from "./draw.js";

const PRICES = [130, 150, 170, 175, 200, 215, 240, 260, 300];
const X = (price) => 30 + (price - 100) * 460 / 850;
const Y = 110;

export default {
    "seconds": 12,
    "steps": 20,
    frame(t) {
        const last = mix(310, 900, t);
        const prices = [...PRICES, last];
        const average = prices.reduce((a, b) => a + b, 0) / prices.length;
        const middle = (prices[4] + prices[5]) / 2;
        const above = prices.filter((price) => price < average).length;
        const ticks = [100, 300, 500, 700, 900].map((price) => line("axis", X(price), Y + 14, X(price), Y + 20) + label(price, X(price), Y + 36)).join("");
        return {
            "picture": line("axis", 20, Y + 14, 500, Y + 14) + ticks + prices.map((price, index) => circle(index === 9 ? "dot-3" : "dot", X(price), Y, index === 9 ? 8 : 6)).join("")
                + line("line-2", X(middle), 62, X(middle), Y + 14) + text(`middle ${number(middle, 1)}`, X(middle), 54, "end")
                + line("line", X(average), 34, X(average), Y + 14) + text(`average ${number(average)}`, X(average), 26, "start"),
            "text": `The last flat costs ${number(last)}. The average is ${number(average)}, and ${above} of the 10 flats cost less than that. The middle value stays at ${number(middle, 1)}.`
        };
    }
};
