import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from model.lora_engine import Runner as _LoRARunner
from model.compute_graph import graph_pointwise
from model import lora as lora_utils


class Runner(_LoRARunner):
    """LoRA finetuning on the point-wise architecture (graph_pointwise / TextFixedDeformImplicit).

    Identical LoRA adapter logic to lora_engine, but uses graph_pointwise instead of
    graph_fine — no DETR, no gate-attention, no hungarian/local_contrast losses.
    Only the text cross-entropy loss (point-wise part classification) is used.
    """

    def build_networks(self, opt):
        if opt.device == 0:
            print("building networks (LoRA pointwise / TextFixedDeformImplicit)...")
        graph = graph_pointwise.Graph(opt).to(opt.device)
        lora_utils.apply_lora(graph, opt)
        graph = graph.to(opt.device)  # move newly created LoRA params to GPU
        self.graph = DDP(
            graph,
            device_ids=[opt.device],
            find_unused_parameters=True,
            static_graph=True,
        )
