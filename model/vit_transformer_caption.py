import torch
import torch.nn as nn
from transformers import ViTModel
from model.transformer_decoder import TransformerDecoderModel


class ViTTransformerCaption(nn.Module):
    def __init__(self, vocab_size, d_model=768, nhead=8, num_layers=6, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        # You already extracted ViT features, so no need to reprocess
        self.decoder = TransformerDecoderModel(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )

    def forward(self, img_feats, tgt_tokens):
        """
        img_feats: [B, S, D] pre-extracted ViT features
        tgt_tokens: [B, T] target token ids
        """
        logits = self.decoder(tgt_tokens, img_feats)
        return logits
