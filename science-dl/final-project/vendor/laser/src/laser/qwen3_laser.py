"""Qwen3 LASER adapter; derived from the upstream LLAMA2Laser mapping.

Copyright (c) 2023 Pratyusha Sharma, Jordan T. Ash, Dipendra Misra.
See ../../LICENSE. Local extension: full fixed-basis FP32 SVD and restoration.
"""

from contextlib import contextmanager
import time

import torch

from laser.llama2_laser import LLAMA2Laser


class Qwen3SVD(LLAMA2Laser):
    """One matrix, decomposed once. Candidates never accumulate weight edits."""

    PROJECTIONS = {"gate_proj": "fc_in", "up_proj": "fc_up", "down_proj": "fc_out"}

    def __init__(self, model, layer, projection):
        if projection not in self.PROJECTIONS:
            raise ValueError(f"Unknown MLP projection: {projection}")
        if not 0 <= layer < model.config.num_hidden_layers:
            raise ValueError(f"Layer out of range: {layer}")
        suffix = self.convert_name(self.PROJECTIONS[projection])
        self.name = f"model.layers.{layer}.{suffix}"
        self.model = model
        self.parameter = self.get_parameter(model, self.name)
        self.original = self.parameter.detach().clone()
        if self.parameter.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        # CUDA's default Jacobi driver failed the reconstruction guard on Qwen.
        # Use QR-based gesvd for accuracy, retaining the same FP32 tolerance.
        self.driver = "gesvd" if self.parameter.device.type == "cuda" else None
        with torch.no_grad():
            weight = self.original.float()
            self.u, self.s, self.vh = torch.linalg.svd(weight, full_matrices=False, driver=self.driver)
            reconstructed = (self.u * self.s) @ self.vh
            self.relative_error = float(torch.linalg.vector_norm(reconstructed - weight)
                                        / torch.linalg.vector_norm(weight).clamp_min(1e-30))
        if self.parameter.device.type == "cuda":
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - started
        if self.relative_error > 1e-5:
            raise RuntimeError(f"SVD reconstruction error too high: {self.relative_error}")

    @contextmanager
    def candidate(self, fraction):
        if not 0 < fraction <= 1:
            raise ValueError("Retained fraction must be in (0, 1]")
        if not torch.equal(self.parameter, self.original):
            raise RuntimeError("Candidate did not start from the original matrix")
        rank = int(len(self.s) * fraction)
        if rank < 1:
            raise ValueError("Retained rank must be positive")
        try:
            # A 100% reference is exactly unchanged, avoiding round-off as a baseline.
            if fraction < 1:
                weight = (self.u[:, :rank] * self.s[:rank]) @ self.vh[:rank]
                self.update_model(self.model, self.name, weight.to(self.original.dtype))
            yield rank
        finally:
            self.update_model(self.model, self.name, self.original)
            if not torch.equal(self.parameter, self.original):
                raise RuntimeError("Failed to restore original matrix")
