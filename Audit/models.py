"""Models: supervised baseline transformer (Step 3) and Decision Transformer (Step 6).

Input token layout produced by dataset.py:
    x[:, :, :64]      normalized power history
    x[:, :, 64:128]   previous-beam one-hot
    x[:, :, 128:130]  gps delta
    x[:, :, 130]      dt slot is not included in _make_window; gps delta only
token dim = 64 + 64 + 2 = 130
"""

import math
import torch
import torch.nn as nn

from config import CFG

TOKEN_DIM = 130
LOC_DIM = 2  # gps position prediction (localization head)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TokenProjector(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # separate linear projections per token type (state / rtg), DT-style
        self.state = nn.Linear(TOKEN_DIM, d_model)
        self.rtg = nn.Linear(1, d_model)
        self.ln = nn.LayerNorm(d_model)

    def forward_state(self, x):
        return self.ln(self.state(x))

    def forward_rtg(self, rtg):
        return self.ln(self.rtg(rtg.unsqueeze(-1)))


class SupervisedBeamTransformer(nn.Module):
    """Step-3 baseline: encoder over context window -> beam logits."""
    def __init__(self, d_model=None, n_heads=None, n_layers=None, dropout=None):
        super().__init__()
        d_model = d_model or CFG.d_model
        self.proj = TokenProjector(d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads or CFG.n_heads,
                                           dim_feedforward=4 * d_model,
                                           dropout=dropout or CFG.dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers or CFG.n_layers)
        self.beam_head = nn.Linear(d_model, CFG.num_beams)
        self.loc_head = nn.Linear(d_model, LOC_DIM)  # auxiliary localization

    def forward(self, x, gps_target=None):
        h = self.encoder(self.pos(self.proj.forward_state(x)))
        beam_logits = self.beam_head(h[:, -1])     # predict best beam at last step
        loc_pred = self.loc_head(h[:, -1])
        if gps_target is not None:
            # aux localization loss computed by caller (Huber); return both outputs
            return beam_logits, loc_pred
        return beam_logits, loc_pred


class DecisionTransformer(nn.Module):
    """GPT-style DT: tokens are (rtg, state, action) per step.

    Simplified skeleton: interleaves rtg+state tokens; action tokens are added
    as learned embeddings of the PREVIOUS action (causality preserved).
    """
    def __init__(self, d_model=None, n_heads=None, n_layers=None, dropout=None):
        super().__init__()
        d_model = d_model or CFG.d_model
        self.proj = TokenProjector(d_model)
        self.act_emb = nn.Embedding(CFG.num_beams, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads or CFG.n_heads,
                                           dim_feedforward=4 * d_model,
                                           dropout=dropout or CFG.dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers or CFG.n_layers)
        self.beam_head = nn.Linear(d_model, CFG.num_beams)
        self.loc_head = nn.Linear(d_model, LOC_DIM)

    def forward(self, rtg, state, actions_prev, use_cache=False):
        """rtg: (B, L), state: (B, L, TOKEN_DIM), actions_prev: (B, L) in [0, 64).

        Sequence per step: [rtg token, state token, prev-action token].
        Prediction for step t's action reads the state token at position t.
        """
        B, L, _ = state.shape
        s_tok = self.proj.forward_state(state)                       # (B, L, D)
        r_tok = self.proj.forward_rtg(rtg)                           # (B, L, D)
        a_tok = self.act_emb(actions_prev)                           # (B, L, D)
        seq = torch.stack([r_tok, s_tok, a_tok], dim=2).reshape(B, 3 * L, -1)
        mask = torch.triu(torch.ones(3 * L, 3 * L, device=state.device), 1).bool()
        h = self.encoder(self.pos(seq), mask=mask)
        # state tokens are at positions 1, 4, 7, ... (0-indexed: 3t+1)
        h_state = h[:, 1::3, :]
        beam_logits = self.beam_head(h_state)                        # (B, L, 64)
        loc_pred = self.loc_head(h_state)                            # (B, L, 2)
        return beam_logits, loc_pred