"""transformers' text models for the zoo (zoo.py): each function takes the spec's options and gives a
module that calls the model as GradWeaver's port takes it, and whose state_dict names its weights as
the port's layers do, so that importWeights() with PyTorch's layout reads them: an attention's
query, key and value Linear modules as nn.MultiheadAttention's in_proj_weight and in_proj_bias
(the matrix of the three, in that order), and its output Linear as out_proj, under the
attention's name; integer buffers left out. With `weights`, a folder of a published model
(config.json and its weights, downloaded and checked by datasets/), read offline; else `config`.
Dropout is 0 (a training step that draws cannot be compared)."""

import torch
from transformers import BertConfig, BertForSequenceClassification


def attention_renamed(state, prefix):
    """`state` (a dict) with the attention at `prefix` (".attention") as nn.MultiheadAttention's."""
    part = lambda name, kind: state.pop(f"{prefix}.self.{name}.{kind}")
    state[f"{prefix}.in_proj_weight"] = torch.cat([part(name, "weight") for name in ("query", "key", "value")])
    state[f"{prefix}.in_proj_bias"] = torch.cat([part(name, "bias") for name in ("query", "key", "value")])
    state[f"{prefix}.out_proj.weight"] = state.pop(f"{prefix}.output.dense.weight")
    state[f"{prefix}.out_proj.bias"] = state.pop(f"{prefix}.output.dense.bias")
    return state


class BertClassifier(torch.nn.Module):
    """BertForSequenceClassification called on token ids (padding 0) and token types, giving its
    scores; its state_dict as the port's (models/bert.js)."""

    def __init__(self, options):
        super().__init__()
        # Attention computed as it is written ("eager"), or as PyTorch's scaled_dot_product_attention
        # ("sdpa", transformers' default, for the benchmark's speed).
        attention = options.get("attention", "eager")
        settings = {"num_labels": options["classes"], "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0, "attn_implementation": attention}
        if options.get("weights"):
            self.inner = BertForSequenceClassification.from_pretrained(options["weights"], local_files_only=True, **settings)
        else:
            self.inner = BertForSequenceClassification(BertConfig(**options["config"], **settings))
        self.layers = self.inner.config.num_hidden_layers

    def forward(self, ids, types):
        return self.inner(input_ids=ids.long(), token_type_ids=types.long(), attention_mask=(ids != 0).long()).logits

    def state_dict(self, *args, **kwargs):
        state = {key.removeprefix("inner."): value for key, value in super().state_dict(*args, **kwargs).items() if value.is_floating_point()}
        for layer in range(self.layers):
            attention_renamed(state, f"bert.encoder.layer.{layer}.attention")
        return state


def bert_classifier(options):
    return BertClassifier(options)
