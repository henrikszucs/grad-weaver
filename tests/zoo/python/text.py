"""transformers' text models for the zoo (zoo.py): each function takes the spec's options and gives a
module that calls the model as GradWeaver's port takes it, and whose state_dict names its weights as
the port's layers do, so that importWeights() with PyTorch's layout reads them: BERT's attention's
query, key and value Linear modules as nn.MultiheadAttention's in_proj_weight and in_proj_bias
(the matrix of the three, in that order), and its output Linear as out_proj, under the attention's
name (GPT-2's as published: its c_attn and c_proj, and its Conv1D modules; Llama's grouped-query
attention as it is: q_proj, k_proj, v_proj, o_proj); integer buffers left out, and an output layer
tied to the token embedding too (the port reads the table at the embedding's key). With `weights`,
a published model's files (downloaded and checked by datasets/), read offline; else `config`.
transformers' own layers throughout: from_pretrained() would otherwise put kernels of the Hugging
Face Hub in their place in training (use_kernels, on by default since transformers 5), downloading
them. Dropout is 0 (a training step that draws cannot be compared). A language model also writes:
write(ids, length), the tokens that transformers' generate() writes after a prompt, taking the
best each time; and search(ids, length, beams, stops), those its beam search writes (beams.py)."""

import torch
from safetensors.torch import load_file
from transformers import BertConfig, BertForSequenceClassification, GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from beams import beam_search, tokens_of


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
            self.inner = BertForSequenceClassification.from_pretrained(options["weights"], local_files_only=True, use_kernels=False, **settings)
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


class LanguageModel(torch.nn.Module):
    """A causal language model of transformers (`inner`) called on token ids [batch, steps], giving
    each step's scores of the next token [batch, steps, tokens]; and what it writes."""

    def forward(self, ids):
        return self.inner(input_ids=ids.long()).logits

    def write(self, ids, length):
        """The tokens that generate() writes after `ids` [1, steps] (at most `length`; fewer
        where it writes the end of a text), the best each time, as a tensor."""
        written = self.inner.generate(input_ids=ids.long(), attention_mask=torch.ones_like(ids, dtype=torch.long), max_new_tokens=length,
                                      do_sample=False, num_beams=1, pad_token_id=self.inner.config.eos_token_id)
        return written[0, ids.shape[1]:]

    def search(self, ids, length, beams, stops, trace=False):
        """The tokens that generate() writes after `ids` [1, steps] by a beam search of `beams` (at
        most `length`; fewer where its best ends at one of `stops`, which it leaves out), as a list;
        with `trace`, beams.py's search and its record, whose tokens must be generate()'s."""
        written = self.inner.generate(input_ids=ids.long(), attention_mask=torch.ones_like(ids, dtype=torch.long), max_new_tokens=length, do_sample=False,
                                      num_beams=beams, length_penalty=1.0, early_stopping=False, eos_token_id=stops, pad_token_id=stops[0])
        best = tokens_of(written[0, ids.shape[1]:], stops)
        if not trace:
            return best
        found = beam_search(lambda rows: self.inner(input_ids=rows).logits[:, -1], ids.long(), length, beams, stops, trace=True)
        if found[0] != best:
            raise AssertionError(f"beams.py's search writes {found[0]} where generate() writes {best}")
        return found

    def floating_state(self, *args, **kwargs):
        """The state_dict's floating tensors, without "inner." and without the output layer's
        weight, which is the token embedding's (tied): safetensors keeps no tensor twice."""
        state = super().state_dict(*args, **kwargs).items()
        return {key.removeprefix("inner."): value for key, value in state if value.is_floating_point() and key != "inner.lm_head.weight"}


class Gpt2(LanguageModel):
    """GPT2LMHeadModel, GPT-2 small (GPT2Config's defaults), from the weights of `weights` (a
    safetensors file of the transformer's keys, "wte.weight", "h.0.attn.c_attn.weight", ...: the
    published model.safetensors), or PyTorch's initialization; its state_dict as published, under
    "transformer.": GPT-2's Conv1D modules, which hold [inputs, outputs], each attention's c_attn
    (query, key and value side by side) and c_proj, which importWeights() reads as they are (the
    port's option `conv1d`)."""

    def __init__(self, options):
        super().__init__()
        config = GPT2Config(resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, attn_implementation=options.get("attention", "eager"))
        self.inner = GPT2LMHeadModel(config)
        if options.get("weights"):
            # The file also holds each attention's causal mask ("h.0.attn.bias"), a buffer of
            # older versions, which this one computes.
            state = {key: value for key, value in load_file(options["weights"]).items() if not key.endswith(".attn.bias")}
            self.inner.transformer.load_state_dict(state, strict=True)

    def state_dict(self, *args, **kwargs):
        return self.floating_state(*args, **kwargs)


def gpt2(options):
    return Gpt2(options)


class ExactRotary(LlamaRotaryEmbedding):
    """transformers' rotary positions, whose angles are calculated in float64 in a model of
    float64: transformers calculates them in float32 in any dtype, so that the float64 run, the
    reference, would carry float32's error in its positions (GradWeaver calculates them in
    float64, and rounds the cosines and sines to the dtype)."""

    def forward(self, x, position_ids):
        if x.dtype != torch.float64:
            return super().forward(x, position_ids)
        size = 2 * self.inv_freq.shape[0]
        inverse = 1.0 / (self.config.rope_parameters["rope_theta"] ** (torch.arange(0, size, 2, dtype=torch.float64, device=x.device) / size))
        angles = position_ids[..., None].double() * inverse
        both = torch.cat((angles, angles), dim=-1)
        return both.cos() * self.attention_scaling, both.sin() * self.attention_scaling


class Llama(LanguageModel):
    """LlamaForCausalLM (SmolLM's), from the folder `weights` (config.json and model.safetensors)
    or of `config` (LlamaConfig's options) with PyTorch's initialization; its state_dict as it is,
    but for the output layer's weight (tied)."""

    def __init__(self, options):
        super().__init__()
        settings = {"attn_implementation": options.get("attention", "eager"), "attention_dropout": 0.0}
        if options.get("weights"):
            self.inner = LlamaForCausalLM.from_pretrained(options["weights"], local_files_only=True, use_kernels=False, dtype=torch.float32, **settings)
        else:
            self.inner = LlamaForCausalLM(LlamaConfig(**options["config"], **settings))
        self.inner.model.rotary_emb.__class__ = ExactRotary

    def state_dict(self, *args, **kwargs):
        return self.floating_state(*args, **kwargs)


def llama(options):
    return Llama(options)
