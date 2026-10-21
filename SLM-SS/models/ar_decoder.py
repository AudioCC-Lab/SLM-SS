"""AR numerical kernels adapted from the research Whisper fork."""
from typing import Iterable, Optional
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
DEBUG = False
att_maps = []

class LayerNorm(nn.LayerNorm):

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).type(x.dtype)

class Linear(nn.Linear):

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

class Adapter(nn.Module):

    def __init__(self, n_state, n_d):
        super().__init__()
        self.down_mlp = nn.Linear(n_state, n_d)
        self.non_linear = nn.LeakyReLU()
        self.up_mlp = nn.Linear(n_d, n_state)

    def forward(self, x):
        x = self.up_mlp(self.non_linear(self.down_mlp(x))) + x
        return x

class MultiHeadAttention(nn.Module):

    def __init__(self, n_state: int, n_head: int, use_lora: bool=False):
        super().__init__()
        self.n_head = n_head
        self.query = Linear(n_state, n_state)
        self.key = Linear(n_state, n_state, bias=False)
        self.value = Linear(n_state, n_state)
        self.out = Linear(n_state, n_state)

    def forward(self, x: Tensor, xa: Optional[Tensor]=None, mask: Optional[Tensor]=None, kv_cache: Optional[dict]=None):
        q = self.query(x)
        if kv_cache is None or xa is None or self.key not in kv_cache:
            k = self.key(x if xa is None else xa)
            v = self.value(x if xa is None else xa)
        else:
            k = kv_cache[self.key]
            v = kv_cache[self.value]
        wv = self.qkv_attention(q, k, v, mask)
        return self.out(wv)

    def qkv_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor]=None):
        (n_batch, n_ctx, n_state) = q.shape
        scale = (n_state // self.n_head) ** (-0.25)
        q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3) * scale
        k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 3, 1) * scale
        v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        qk = q @ k
        if mask is not None:
            qk = qk + mask[:n_ctx, :n_ctx]
        w = F.softmax(qk.float(), dim=-1).to(q.dtype)
        if DEBUG:
            global att_maps
            att_maps.append(w[0].detach().cpu())
        return (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2)

class ResidualAttentionBlock(nn.Module):

    def __init__(self, n_state: int, n_head: int, cross_attention: bool=False, use_lora: bool=False, adapter_dim: int=256):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head, use_lora)
        self.attn_ln = LayerNorm(n_state)
        self.cross_attn = MultiHeadAttention(n_state, n_head, use_lora) if cross_attention else None
        self.cross_attn_ln = LayerNorm(n_state) if cross_attention else None
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(Linear(n_state, n_mlp), nn.GELU(), Linear(n_mlp, n_state))
        self.mlp_ln = LayerNorm(n_state)
        self.adapter_1 = Adapter(n_state, adapter_dim) if use_lora else None
        self.adapter_2 = Adapter(n_state, adapter_dim) if use_lora else None

    def forward(self, x: Tensor, xa: Optional[Tensor]=None, mask: Optional[Tensor]=None, kv_cache: Optional[dict]=None):
        x = x + self.attn(self.attn_ln(x), mask=mask, kv_cache=kv_cache)
        if self.adapter_1:
            x = self.adapter_1(x)
        if self.cross_attn:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa, kv_cache=kv_cache)
        x = x + self.mlp(self.mlp_ln(x))
        if self.adapter_2:
            x = self.adapter_2(x)
        return x

class TextDecoder(nn.Module):

    def __init__(self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int, mem_ctx: int=16, use_lora: bool=False, adapter_dim: int=256):
        super().__init__()
        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))
        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList([ResidualAttentionBlock(n_state, n_head, cross_attention=True, use_lora=use_lora, adapter_dim=adapter_dim) for _ in range(n_layer)])
        self.ln = LayerNorm(n_state)
        self.use_checkpoint = False
        self.mem_ctx = mem_ctx
        mask = torch.empty(n_ctx, n_ctx).fill_(-np.inf).triu_(1)
        self.register_buffer('mask', mask, persistent=False)
        self.n_state = n_state

    def forward(self, x: Tensor, xa: Tensor, kv_cache: Optional[dict]=None, task_id: int=0, mem=None):
        """
        x : torch.LongTensor, shape = (batch_size, <= n_ctx)
            the text tokens
        xa : torch.Tensor, shape = (batch_size, n_mels, n_audio_ctx)
            the encoded audio features to be attended on
        """
        offset = next(iter(kv_cache.values())).shape[1] if kv_cache else 0
        x = self.token_embedding(x) + self.positional_embedding[offset:offset + x.shape[-1]]
        x = x.to(xa.dtype)
        for block in self.blocks:
            if self.use_checkpoint and str(x.device) != 'cpu':
                x = torch.utils.checkpoint.checkpoint(block, x, xa, self.mask, kv_cache, use_reentrant=False)
            else:
                x = block(x, xa, mask=self.mask, kv_cache=kv_cache)
        x = self.ln(x)
        logits = (x @ torch.transpose(self.token_embedding.weight.to(x.dtype), 0, 1)).float()
        return logits
