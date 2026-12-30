"""A translator for the zoo (zoo.py): torch.nn.Transformer (batch_first, post-norm, ReLU, its encoder's
and decoder's last LayerNorm), the source's and the target's tokens through embeddings of their
own ("source_embedding", "target_embedding") with learned positions added ("source_positions",
"target_positions", nn.Embedding of the steps), and the scores of the next target token ("head"):
padding masks on both sides (token 0), the decoder causal. Called on the source's tokens and the
target's input [batch, steps] each. Dropout at 0. It also writes: write(source, prompt, length),
the target's tokens after a prompt, the best each time, as the greedy decoding of PyTorch's
translation tutorial over torch.nn.Transformer (the encoder once, the decoder on what was written);
and search(source, prompt, length, beams, stops), those transformers' beam search writes (beams.py)."""

import torch

from beams import beam_search


class Translator(torch.nn.Module):
    def __init__(self, options):
        super().__init__()
        width = options["width"]
        self.source_embedding = torch.nn.Embedding(options["sourceVocabulary"], width)
        self.source_positions = torch.nn.Embedding(options["sourceSteps"], width)
        self.target_embedding = torch.nn.Embedding(options["targetVocabulary"], width)
        self.target_positions = torch.nn.Embedding(options["targetSteps"], width)
        self.transformer = torch.nn.Transformer(d_model=width, nhead=options["heads"], num_encoder_layers=options["layers"], num_decoder_layers=options["layers"],
                                                dim_feedforward=options["feedforward"], dropout=0.0, batch_first=True)
        self.head = torch.nn.Linear(width, options["targetVocabulary"])

    def forward(self, source, target):
        source, target = source.long(), target.long()
        steps = target.shape[1]
        sources = self.source_embedding(source) + self.source_positions.weight[:source.shape[1]]
        targets = self.target_embedding(target) + self.target_positions.weight[:steps]
        causal = torch.nn.Transformer.generate_square_subsequent_mask(steps, device=target.device, dtype=sources.dtype)
        decoded = self.transformer(sources, targets, tgt_mask=causal, src_key_padding_mask=source == 0, tgt_key_padding_mask=target == 0,
                                   memory_key_padding_mask=source == 0, tgt_is_causal=True)
        return self.head(decoded)

    def write(self, source, prompt, length):
        """The `length` tokens written after `prompt` [1, steps] for `source` [1, steps], the best
        each time, as a tensor: the source encoded once, and the decoder run on the target so far,
        causal and masked by the padding of both, as forward() runs it."""
        source, target = source.long(), prompt.long()
        memory = self.transformer.encoder(self.source_embedding(source) + self.source_positions.weight[:source.shape[1]], src_key_padding_mask=source == 0)
        for _ in range(length):
            steps = target.shape[1]
            targets = self.target_embedding(target) + self.target_positions.weight[:steps]
            causal = torch.nn.Transformer.generate_square_subsequent_mask(steps, device=target.device, dtype=targets.dtype)
            decoded = self.transformer.decoder(targets, memory, tgt_mask=causal, tgt_key_padding_mask=target == 0, memory_key_padding_mask=source == 0, tgt_is_causal=True)
            target = torch.cat([target, self.head(decoded[:, -1]).argmax(-1, keepdim=True)], dim=1)
        return target[0, prompt.shape[1]:]

    def search(self, source, prompt, length, beams, stops, trace=False):
        """The target's tokens after `prompt` [1, steps] for `source` [1, steps] by transformers' beam
        search of `beams` (beams.py, its scores those of forward() on each beam's target so far),
        without the stop token that ends it; with `trace`, also its record and candidates."""
        source = source.long()
        return beam_search(lambda rows: self(source.expand(rows.shape[0], -1), rows)[:, -1], prompt.long(), length, beams, stops, trace=trace)


def translator(options):
    # PyTorch's fast path of inference off (torch._transformer_encoder_layer_fwd, nested tensors):
    # PyTorch 2.16 takes it under the CPU's autocast too, where it fails ("expected scalar type
    # Float but found BFloat16"), and the port is compared with the layers' own operations.
    torch.backends.mha.set_fastpath_enabled(False)
    return Translator(options)
