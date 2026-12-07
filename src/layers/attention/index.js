// The attention layers: MultiHeadAttention and GroupQueryAttention, with heads of their own
// (heads.js), and Attention and AdditiveAttention, with one head and no projections (scored.js).
// inputs.js checks what they are connected to.

export { GroupQueryAttention } from "./grouped.js";
export { MultiHeadAttention } from "./multi-head.js";
export { AdditiveAttention, Attention } from "./scored.js";
