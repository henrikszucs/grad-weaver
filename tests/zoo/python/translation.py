"""A translator for the zoo (zoo.py): torch.nn.Transformer (batch_first, post-norm, ReLU, its encoder's
and decoder's last LayerNorm), the source's and the target's tokens through embeddings of their
own ("source_embedding", "target_embedding") with learned positions added ("source_positions",
"target_positions", nn.Embedding of the steps), and the scores of the next target token ("head"):
padding masks on both sides (token 0), the decoder causal. Called on the source's tokens and the
target's input [batch, steps] each. Dropout at 0."""

import torch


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


def translator(options):
    return Translator(options)
