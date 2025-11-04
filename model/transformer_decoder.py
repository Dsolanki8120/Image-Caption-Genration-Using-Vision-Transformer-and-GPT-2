import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: [B, T, D]
        return x + self.pe[:, :x.size(1), :]


class TransformerDecoderModel(nn.Module):
    def __init__(self, vocab_size, d_model=768, nhead=8, num_layers=6, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_linear = nn.Linear(d_model, vocab_size)

    def forward(self, tgt_tokens, memory, tgt_mask=None):
        # tgt_tokens: [B, T]
        x = self.token_embed(tgt_tokens)  # [B, T, D]
        x = self.pos_enc(x)
        # transformer expects shape [T, B, D]
        x = x.permute(1, 0, 2)
        mem = memory.permute(1, 0, 2)  # [S, B, D] where S=num_patches+1

        # auto-regressive mask
        if tgt_mask is None:
            T = x.size(0)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(T).to(x.device)

        decoded = self.transformer_decoder(tgt=x, memory=mem, tgt_mask=tgt_mask)
        decoded = decoded.permute(1, 0, 2)  # [B, T, D]
        logits = self.output_linear(decoded)
        return logits
