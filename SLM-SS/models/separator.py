"""Pure PyTorch WavLM-to-audio-token separator."""
from types import SimpleNamespace
import torch
from torch import nn
from .wavlm.WavLM import WavLM, WavLMConfig
from .ar_decoder import TextDecoder, MultiHeadAttention


class Separator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dims = SimpleNamespace(**config["decoder"])
        d = self.dims
        adapter = config["adapter"]
        self.decoder = TextDecoder(
            d.n_vocab, d.n_text_ctx, d.n_text_state, d.n_text_head,
            d.n_text_layer, mem_ctx=0, use_lora=adapter["enabled"],
            adapter_dim=adapter["dim"],
        )
        self.encoder = WavLM(WavLMConfig(config["encoder"]),
                            use_lora=adapter["enabled"], adapter_dim=adapter["dim"])
        self.wavlm_weights = nn.Linear(self.encoder.cfg.encoder_layers + 1, 1, bias=False)
        self.en_de_proj = nn.Linear(self.encoder.cfg.encoder_embed_dim, d.n_text_state, bias=False)
        self.wavlm_ln = nn.LayerNorm(d.n_text_state, bias=False)

    def encode(self, audio):
        _, reps = self.encoder.extract_features(
            audio, mem=None, mask=False, output_layer=self.encoder.cfg.encoder_layers + 1,
            ret_layer_results=True,
        )[0]
        reps = torch.stack([x[0].transpose(0, 1) for x in reps], dim=-1)
        return self.wavlm_ln(self.en_de_proj(self.wavlm_weights(reps).squeeze(-1)))

    def forward(self, audio, tokens):
        return self.decoder(tokens, self.encode(audio))

    def install_kv_cache_hooks(self, cache=None):
        cache, hooks = dict(cache or {}), []

        def save(module, _, output):
            if module not in cache or output.shape[1] > self.decoder.positional_embedding.shape[0]:
                cache[module] = output
            else:
                cache[module] = torch.cat([cache[module], output], dim=1).detach()
            return cache[module]

        for layer in self.decoder.modules():
            if isinstance(layer, MultiHeadAttention):
                hooks.extend([layer.key.register_forward_hook(save), layer.value.register_forward_hook(save)])
        return cache, hooks
