"""A mixture of experts for the zoo (zoo.py): a small language model of characters, written in
torch.nn, whose layers' feed-forward is Mixtral's sparse block (Jiang et al., 2024), its forward as
transformers' MixtralSparseMoeBlock had it before its experts were fused into one tensor: a router
("gate", a Linear without bias) scores the experts for each token; their softmax, in float32; the
best 2 by torch.topk, their weights made to sum to 1; and each expert ("experts.<e>": Linear
modules w1, w3 and w2 without biases, SiLU of w1's times w3's through w2) runs on the tokens routed
to it, its outputs times their weights added into the tokens' places by index_add_, the experts in
their order. No auxiliary loss of the router's balance (transformers' Mixtral leaves it out unless
asked for its router's scores).

Around it: the tokens' embedding ("embed") and learned positions ("positions", nn.Embedding of the
steps) added; layers ("layers.<i>") of a layer normalization ("input_layernorm"), causal
self-attention ("self_attn", nn.MultiheadAttention, batch_first) and its residual sum, a layer
normalization ("post_attention_layernorm") and the experts ("block_sparse_moe") and their residual
sum; a last normalization ("norm") and the next character's scores ("lm_head", without bias).
Called on token ids [batch, steps] (steps at most the positions'), giving each step's scores of
the next token; write() takes the best each time."""

import torch
import torch.nn.functional as F


class Expert(torch.nn.Module):
    """Mixtral's expert (MixtralBlockSparseTop2MLP): w2(silu(w1(x)) * w3(x))."""

    def __init__(self, width, inner):
        super().__init__()
        self.w1 = torch.nn.Linear(width, inner, bias=False)
        self.w2 = torch.nn.Linear(inner, width, bias=False)
        self.w3 = torch.nn.Linear(width, inner, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SparseExperts(torch.nn.Module):
    """Mixtral's sparse block of `experts`, each token routed to its `best`."""

    def __init__(self, width, inner, experts, best):
        super().__init__()
        self.best = best
        self.gate = torch.nn.Linear(width, experts, bias=False)
        self.experts = torch.nn.ModuleList(Expert(width, inner) for _ in range(experts))

    def forward(self, hidden):
        batch, steps, width = hidden.shape
        hidden = hidden.view(-1, width)
        scores = self.gate(hidden)
        weights = F.softmax(scores, dim=1, dtype=torch.float)
        weights, chosen = torch.topk(weights, self.best, dim=-1)
        weights /= weights.sum(dim=-1, keepdim=True)
        weights = weights.to(hidden.dtype)
        mixed = torch.zeros((batch * steps, width), dtype=hidden.dtype, device=hidden.device)
        # [experts, best, tokens]: which tokens each expert takes, and in which of their places.
        mask = F.one_hot(chosen, num_classes=len(self.experts)).permute(2, 1, 0)
        for expert in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero():
            place, token = torch.where(mask[expert].squeeze(0))
            outputs = self.experts[expert](hidden[None, token].reshape(-1, width)) * weights[token, place, None]
            mixed.index_add_(0, token, outputs.to(hidden.dtype))
        return mixed.reshape(batch, steps, width)


class Layer(torch.nn.Module):
    """Causal self-attention and the experts, each after a layer normalization, with residual sums."""

    def __init__(self, options):
        super().__init__()
        width = options["width"]
        self.input_layernorm = torch.nn.LayerNorm(width)
        self.self_attn = torch.nn.MultiheadAttention(width, options["heads"], dropout=0.0, batch_first=True)
        self.post_attention_layernorm = torch.nn.LayerNorm(width)
        self.block_sparse_moe = SparseExperts(width, options["inner"], options["experts"], options["best"])

    def forward(self, x, causal):
        normal = self.input_layernorm(x)
        x = x + self.self_attn(normal, normal, normal, attn_mask=causal, need_weights=False)[0]
        return x + self.block_sparse_moe(self.post_attention_layernorm(x))


class Mixture(torch.nn.Module):
    """The language model: `vocabulary`, `steps`, `width`, `layers`, `heads`, and the experts'
    `inner` width, their number (`experts`) and how many each token is routed to (`best`)."""

    def __init__(self, options):
        super().__init__()
        width = options["width"]
        self.embed = torch.nn.Embedding(options["vocabulary"], width)
        self.positions = torch.nn.Embedding(options["steps"], width)
        self.layers = torch.nn.ModuleList(Layer(options) for _ in range(options["layers"]))
        self.norm = torch.nn.LayerNorm(width)
        self.lm_head = torch.nn.Linear(width, options["vocabulary"], bias=False)

    def forward(self, ids):
        ids = ids.long()
        steps = ids.shape[1]
        x = self.embed(ids) + self.positions.weight[:steps]
        causal = torch.nn.Transformer.generate_square_subsequent_mask(steps, device=ids.device, dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, causal)
        return self.lm_head(self.norm(x))

    def write(self, ids, length):
        """The `length` tokens written after `ids` [1, steps], the best each time, as a tensor
        (the prompt and what it writes within the positions)."""
        tokens = ids.long()
        for _ in range(length):
            best = self(tokens)[:, -1].argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, best], dim=1)
        return tokens[0, ids.shape[1]:]


def mixture(options):
    return Mixture(options)
