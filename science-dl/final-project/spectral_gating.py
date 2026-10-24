"""Frozen-basis spectral linear layers; only gate logits are trainable."""

from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Formulation = Literal["independent", "cutoff"]


class SpectralLinear(nn.Module):
    """Use ``from_linear`` or ``from_factors`` to construct a gated layer.

    Factors follow torch.linalg.svd: W = U @ diag(s) @ Vh, where W has
    shape (out_features, in_features). Supplied factors are copied and detached.
    Only real float32/float64 factors are supported. SVD bases supplied by the
    caller must be orthonormal; no expensive orthogonality check is performed.
    """

    def __init__(
        self,
        U: Tensor,
        s: Tensor,
        Vh: Tensor,
        bias: Tensor | None = None,
        *,
        formulation: Formulation,
        initial_gates: float | Tensor | None = None,
        initial_cutoff: float | None = None,
        temperature: float | None = None,
    ):
        super().__init__()
        if U.ndim != 2 or s.ndim != 1 or Vh.ndim != 2:
            raise ValueError("Expected matrix U, vector s, and matrix Vh")
        rank = s.numel()
        self.out_features, self.in_features = U.shape[0], Vh.shape[1]
        if rank == 0 or rank != min(self.out_features, self.in_features):
            raise ValueError("Factors must describe a nonempty reduced SVD")
        if U.shape[1] != rank or Vh.shape[0] != rank:
            raise ValueError("Incompatible factor dimensions")
        if bias is not None and bias.shape != (self.out_features,):
            raise ValueError("Bias must have shape (out_features,)")
        tensors = [U, s, Vh] + ([] if bias is None else [bias])
        for tensor in tensors:
            if tensor.dtype not in (torch.float32, torch.float64):
                raise ValueError("Factors and bias must use float32 or float64")
            if tensor.dtype != U.dtype or tensor.device != U.device:
                raise ValueError("Factors and bias must share dtype and device")
            if not torch.isfinite(tensor).all():
                raise ValueError("Factors and bias must be finite")
        if (s < 0).any() or (s[:-1] < s[1:]).any():
            raise ValueError("Singular values must be nonnegative and descending")
        self.formulation = formulation
        self.register_buffer("U", U.detach().clone())
        self.register_buffer("s", s.detach().clone())
        self.register_buffer("Vh", Vh.detach().clone())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

        if formulation == "independent":
            if initial_gates is None or initial_cutoff is not None or temperature is not None:
                raise ValueError("Independent gates require only initial_gates")
            gates = torch.as_tensor(initial_gates, dtype=U.dtype, device=U.device).detach()
            if gates.ndim == 0:
                gates = gates.expand(rank)
            if gates.shape != (rank,):
                raise ValueError("initial_gates must be a scalar or a rank-length vector")
            if not torch.isfinite(gates).all() or not ((gates > 0) & (gates < 1)).all():
                raise ValueError("Initial gates must be finite and strictly between 0 and 1")
            self.gate_logits = nn.Parameter(torch.logit(gates).clone())
            self.register_buffer("temperature", None)
        elif formulation == "cutoff":
            if initial_gates is not None or initial_cutoff is None or temperature is None:
                raise ValueError("Cutoff gates require initial_cutoff and temperature only")
            cutoff = U.new_tensor(initial_cutoff)
            temp = U.new_tensor(temperature)
            if cutoff.ndim != 0 or not torch.isfinite(cutoff) or not 0 < cutoff < rank + 1:
                raise ValueError("Initial cutoff must be finite and strictly inside (0, rank + 1)")
            if temp.ndim != 0 or not torch.isfinite(temp) or not temp > 0:
                raise ValueError("Temperature must be finite and positive")
            logits = torch.logit(cutoff / (rank + 1))
            if not torch.isfinite(logits):
                raise ValueError(
                    "Initial cutoff cannot be represented by finite logits in this dtype"
                )
            self.gate_logits = nn.Parameter(logits)
            self.register_buffer("temperature", temp)
        else:
            raise ValueError(f"Unknown formulation: {formulation!r}")

    @classmethod
    def from_linear(cls, layer: nn.Linear, **kwargs) -> "SpectralLinear":
        """Compute the original weight's reduced SVD once, without autograd."""
        if layer.weight.dtype not in (torch.float32, torch.float64):
            raise ValueError("Linear weight must use float32 or float64")
        with torch.no_grad():
            U, s, Vh = torch.linalg.svd(layer.weight, full_matrices=False)
        return cls(U, s, Vh, layer.bias, **kwargs)

    @classmethod
    def from_factors(
        cls, U: Tensor, s: Tensor, Vh: Tensor, bias=None, **kwargs
    ) -> "SpectralLinear":
        """Use supplied reduced SVD factors, including controlled scaled spectra."""
        return cls(U, s, Vh, bias, **kwargs)

    @property
    def cutoff(self) -> Tensor | None:
        """Differentiable cutoff position, or None for independent gates."""
        if self.formulation == "cutoff":
            return (self.s.numel() + 1) * self.gate_logits.sigmoid()
        return None

    @property
    def gates(self) -> Tensor:
        """Differentiable vector in original singular-value order."""
        if self.formulation == "independent":
            return self.gate_logits.sigmoid()
        indices = torch.arange(1, self.s.numel() + 1, device=self.s.device, dtype=self.s.dtype)
        return torch.sigmoid((self.cutoff - indices) / self.temperature)

    def effective_weight(self) -> Tensor:
        """Materialize the gated weight for optional inspection/reference use."""
        return (self.U * (self.s * self.gates)) @ self.Vh

    def forward(self, inputs: Tensor) -> Tensor:
        components = F.linear(inputs, self.Vh)
        return F.linear(components * (self.s * self.gates), self.U, self.bias)

    def checkpoint(self) -> dict:
        """Return a standalone snapshot suitable for torch.save/weights_only load.

        Dimensions, bias presence, dtype and device are encoded by the tensors.
        The envelope supplies formulation/version; state_dict supplies all values.
        """
        return {
            "version": 1,
            "formulation": self.formulation,
            "state_dict": {key: value.detach().clone() for key, value in self.state_dict().items()},
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping) -> "SpectralLinear":
        """Restore without the source layer or a new SVD; use torch.load map_location."""
        if checkpoint["version"] != 1:
            raise ValueError("Unsupported SpectralLinear checkpoint version")
        state = checkpoint["state_dict"]
        formulation = checkpoint["formulation"]
        if formulation not in ("independent", "cutoff"):
            raise ValueError(f"Unknown formulation: {formulation!r}")
        # Interior placeholders only allocate the right parameter shape. The
        # saved logits replace them verbatim, including saturated learned gates.
        options = (
            {"initial_gates": 0.5}
            if formulation == "independent"
            else {
                "initial_cutoff": (state["s"].numel() + 1) / 2,
                "temperature": state["temperature"].item(),
            }
        )
        module = cls.from_factors(
            state["U"],
            state["s"],
            state["Vh"],
            state.get("bias"),
            formulation=formulation,
            **options,
        )
        module.load_state_dict(state)
        return module
