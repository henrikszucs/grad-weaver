// "js" kernels of attention and attentionGrad (ops/definitions/composite/attention.js and
// attention-grad.js), and of attentionDropout and attentionDropoutGrad (attention-dropout.js):
// the loops of attention-heads.js, one head of one sample at a time, as a job whose units the
// device's threads share when it has several.

import "../../../ops/definitions/index.js";
import { defineJob } from "../threads/jobs.js";
import { runJob } from "../threads/run.js";
import { attend, attendGrad, headsOf } from "./attention-heads.js";
import { compositeKernel } from "./composite.js";
import { roundingOf } from "./dtypes.js";

// The products of a head: steps x positions scores of keyDim terms, and as many weights times
// values of valueDim terms; the gradient has about three times as many.
const workOf = ({ query, key, value }) => headsOf({ query }) * query.shape[1] * key.shape[1] * (query.shape[3] + value.shape[3]);
const operand = ({ data, shape }) => ({ data, shape });

defineJob("attention", {
    "units": headsOf,
    "work": workOf,
    "run": (job, start, end) => attend(job, start, end)
});
defineJob("attentionGrad", {
    "units": headsOf,
    "work": (job) => 3 * workOf(job),
    "run": (job, start, end) => attendGrad(job, roundingOf(job.dtype), start, end)
});

compositeKernel("attention", "js.attention.heads", ([query, key, value, mask], output, { causal }, round, device) => runJob(device, "attention", {
    "query": operand(query), "key": operand(key), "value": operand(value), "mask": operand(mask), causal, "dtype": output.dtype, "output": output.data
}, output.data));

compositeKernel("attentionGrad", "js.attentionGrad.heads", ([query, key, value, mask, result, gradient], output, { causal }, round, device) => runJob(device, "attentionGrad", {
    "query": operand(query), "key": operand(key), "value": operand(value), "mask": operand(mask),
    "result": operand(result), "gradient": operand(gradient), causal, "dtype": output.dtype, "output": output.data
}, output.data));

// The dropout of a job: the op's attributes and the step.
const dropoutOf = ({ rate, seed, stream }, step) => ({ rate, seed, stream, "counter": step.data[0] });

compositeKernel("attentionDropout", "js.attentionDropout.heads", ([query, key, value, mask, step], output, attrs, round, device) => runJob(device, "attention", {
    "query": operand(query), "key": operand(key), "value": operand(value), "mask": operand(mask), "causal": attrs.causal,
    "dtype": output.dtype, "output": output.data, "dropout": dropoutOf(attrs, step)
}, output.data));

compositeKernel("attentionDropoutGrad", "js.attentionDropoutGrad.heads", ([query, key, value, mask, step, result, gradient], output, attrs, round, device) => runJob(device, "attentionGrad", {
    "query": operand(query), "key": operand(key), "value": operand(value), "mask": operand(mask),
    "result": operand(result), "gradient": operand(gradient), "causal": attrs.causal, "dtype": output.dtype, "output": output.data,
    "dropout": dropoutOf(attrs, step)
}, output.data));
