import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from model.compute_graph import graph_fine
from model.fine_engine import Runner as FineRunner
from model import lora as lora_utils

# ============================ stage-2 finetuning via LoRA ============================
# Same graph, data pipeline and self-supervised losses as fine_engine (see
# model/compute_graph/graph_fine.py + options/fine.yaml). The only change is
# *how* stage-2 finetuning happens: instead of fully updating
# visual_impl_mlp / fuse / part_transformer, we freeze the whole graph
# (as loaded from the stage-1 distillation checkpoint, opt.load) and train
# only low-rank LoRA adapters attached to their nn.Linear sublayers.

class Runner(FineRunner):

    def build_networks(self, opt):
        if opt.device == 0:
            print("building networks (LoRA finetuning)...")
        graph = graph_fine.Graph(opt).to(opt.device)
        lora_utils.apply_lora(graph, opt)
        graph = graph.to(opt.device)  # move newly created LoRA params to GPU
        self.graph = DDP(
            graph,
            device_ids=[opt.device],
            find_unused_parameters=True,
            static_graph=True,
        )

    def setup_optimizer(self, opt):
        if opt.device == 0:
            print("setting up optimizers...")

        lora_nodecay, lora_decay, full_nodecay, full_decay = [], [], [], []
        also_train_full = getattr(opt.lora, "also_train_full", None) or []

        for name, param in self.graph.named_parameters():
            if not param.requires_grad:
                continue
            is_lora = "lora_A" in name or "lora_B" in name
            is_full = any(k in name for k in also_train_full)
            nodecay = param.ndim <= 1 or name.endswith(".bias")
            if is_lora:
                (lora_nodecay if nodecay else lora_decay).append(param)
            elif is_full:
                (full_nodecay if nodecay else full_decay).append(param)
            else:
                # requires_grad True but not routed above shouldn't happen;
                # fail loudly instead of silently dropping it from the optimizer
                raise RuntimeError("trainable param '{}' not covered by LoRA or also_train_full".format(name))

        lora_lr = getattr(opt.lora, "lr", None) or opt.optim.lr
        optim_dict = [
            {'params': lora_nodecay, 'lr': lora_lr, 'weight_decay': 0.},
            {'params': lora_decay, 'lr': lora_lr, 'weight_decay': getattr(opt.lora, "weight_decay", 0.)},
            {'params': full_nodecay, 'lr': opt.optim.lr, 'weight_decay': 0.},
            {'params': full_decay, 'lr': opt.optim.lr, 'weight_decay': opt.optim.weight_decay},
        ]

        self.optim = torch.optim.AdamW(optim_dict, betas=(0.9, 0.95))
        if opt.optim.sched:
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, opt.max_epoch)
        if opt.optim.amp:
            self.scaler = torch.cuda.amp.GradScaler()
