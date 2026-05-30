from typing import Optional, Tuple

import torch
from torch.cuda.amp import autocast

from .scr_map import SceneCoordinateMap


class MappingGraphRunner:
    def __init__(
        self,
        scene_map: SceneCoordinateMap,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        half_precision: bool,
        cuda_graph: bool,
        cuda_graph_warmup: int,
    ):
        self.scene_map = scene_map
        self.optimizer = optimizer
        self.device = device
        self.half_precision = bool(half_precision)
        self.cuda_graph = bool(cuda_graph)
        self.cuda_graph_warmup = int(cuda_graph_warmup)

        self._full_graph: Optional[torch.cuda.CUDAGraph] = None
        self._full_signature: Optional[Tuple[Tuple[int, ...], torch.dtype, Tuple[int, ...], torch.dtype, bool]] = None
        self._full_features: Optional[torch.Tensor] = None
        self._full_targets: Optional[torch.Tensor] = None
        self._full_loss: Optional[torch.Tensor] = None

    def initialize_capturable_adamw_state(self) -> None:
        for group in self.optimizer.param_groups:
            if group.get("amsgrad", False):
                raise RuntimeError("Full mapping CUDA Graph does not support AdamW amsgrad=True.")
            for param in group["params"]:
                state = self.optimizer.state[param]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=param.device)
                    state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)

    def ensure_full_graph(self, sample_features: torch.Tensor, sample_targets: torch.Tensor) -> None:
        if not self.cuda_graph:
            return
        if self.device.type != "cuda":
            raise RuntimeError("scr_map.cuda_graph=true requires a CUDA device.")

        signature = (
            tuple(sample_features.shape),
            sample_features.dtype,
            tuple(sample_targets.shape),
            sample_targets.dtype,
            bool(self.half_precision),
        )
        if self._full_graph is not None and self._full_signature == signature:
            return

        self._full_features = torch.empty_like(sample_features)
        self._full_targets = torch.empty_like(sample_targets)
        self._full_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        self._full_features.copy_(sample_features)
        self._full_targets.copy_(sample_targets)
        self.initialize_capturable_adamw_state()
        self.scene_map.map_head.train()

        warmup = max(1, int(self.cuda_graph_warmup))
        warmup_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)
        with torch.cuda.stream(warmup_stream):
            for _ in range(warmup):
                self.optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=self.half_precision, cache_enabled=False):
                    predicted = self.scene_map.regress_global_coordinates(self._full_features)
                    loss = torch.mean((predicted - self._full_targets) ** 2)
                loss.backward()
        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        self.optimizer.zero_grad(set_to_none=False)

        self._full_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._full_graph):
            self.optimizer.zero_grad(set_to_none=False)
            with autocast(enabled=self.half_precision, cache_enabled=False):
                predicted = self.scene_map.regress_global_coordinates(self._full_features)
                loss = torch.mean((predicted - self._full_targets) ** 2)
            loss.backward()
            self.optimizer.step()
            self._full_loss.copy_(loss.detach().float())

        self._full_signature = signature
        torch.cuda.synchronize(self.device)

    def run_full_graph(self, sample_features: torch.Tensor, sample_targets: torch.Tensor) -> float:
        self.ensure_full_graph(sample_features, sample_targets)
        if self._full_graph is None or self._full_features is None or self._full_targets is None:
            raise RuntimeError("Full mapping CUDA Graph was not initialized.")
        self._full_features.copy_(sample_features)
        self._full_targets.copy_(sample_targets)
        self._full_graph.replay()
        if self._full_loss is None:
            return 0.0
        return float(self._full_loss.item())
