"""
Low-rank adapter (LoRA) injection for the stage-2 finetuning graph.

Replaces the previous approach of fully fine-tuning selected modules
(visual_impl_mlp, fuse, part_transformer -- see fine_engine.setup_optimizer)
with LoRA adapters on their nn.Linear sublayers: the pretrained weight
is frozen and a low-rank delta (B @ A) is learned on top of it.

Only nn.Linear submodules are wrapped. nn.MultiheadAttention's fused
in_proj_weight (used inside part_transformer's self/cross-attention) is
a raw Parameter rather than a Linear submodule, so it is left frozen;
only its out_proj (already an nn.Linear) receives an adapter.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Linear):
    """Drop-in replacement for nn.Linear that keeps the original `weight`/`bias`
    parameter names (so a pretrained state_dict still loads via strict=False)
    and adds a frozen-base + trainable low-rank delta on top.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None)
        with torch.no_grad():
            self.weight.copy_(base.weight)
            if base.bias is not None:
                self.bias.copy_(base.bias)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.r = r
        self.scaling = alpha / r
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros(r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B starts at zero so the adapter is a no-op at init (matches the
        # loaded stage-1 checkpoint exactly until training moves it away from 0)

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        delta = F.linear(self.lora_dropout(x), self.lora_A)
        delta = F.linear(delta, self.lora_B) * self.scaling
        return out + delta


def _inject(module: nn.Module, target_substrings, r, alpha, dropout, prefix=""):
    replaced = []
    for name, child in module.named_children():
        full_name = "{}.{}".format(prefix, name) if prefix else name
        if isinstance(child, nn.Linear) and any(t in full_name for t in target_substrings):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            replaced.append(full_name)
        else:
            replaced += _inject(child, target_substrings, r, alpha, dropout, prefix=full_name)
    return replaced


def apply_lora(graph: nn.Module, opt):
    """Freeze the whole graph, then attach LoRA adapters to the nn.Linear
    layers inside opt.lora.target_modules, and re-enable full-parameter
    training for opt.lora.also_train_full (small modules like query
    embeddings, cheap enough to leave untouched by LoRA).
    """
    for p in graph.parameters():
        p.requires_grad_(False)

    replaced = _inject(
        graph,
        opt.lora.target_modules,
        opt.lora.rank,
        opt.lora.alpha,
        opt.lora.dropout,
    )

    also_train_full = getattr(opt.lora, "also_train_full", None) or []
    for name, param in graph.named_parameters():
        if any(k in name for k in also_train_full):
            param.requires_grad_(True)

    if opt.device == 0:
        n_trainable = sum(p.numel() for p in graph.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in graph.parameters())
        print("LoRA: wrapped {} Linear layers under {}".format(len(replaced), opt.lora.target_modules))
        for name in replaced:
            print("  - {}".format(name))
        print("LoRA: trainable params {:,} / {:,} ({:.3%})".format(n_trainable, n_total, n_trainable / n_total))

    return replaced
