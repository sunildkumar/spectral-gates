"""Frozen-basis spectral linear layers; only gate logits are trainable."""

from collections.abc import Mapping
from contextlib import contextmanager
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Formulation = Literal["independent", "cutoff"]


class BoundedCutoff:
    """Map finite logits to a fixed, explicit interval in component positions.

    The bound can extend beyond the spectrum without adding components.
    SpectralLinear stores the bound as a frozen buffer in version-2 envelopes;
    version-1 envelopes continue to use rank + 1.
    """

    @staticmethod
    def initial_logit(cutoff: Tensor, bound: Tensor) -> Tensor:
        if bound.ndim != 0 or not torch.isfinite(bound) or not bound > 0:
            raise ValueError("Cutoff bound must be finite and positive")
        if cutoff.ndim != 0 or not torch.isfinite(cutoff) or not 0 < cutoff < bound:
            raise ValueError("Initial cutoff must be finite and strictly inside its bound")
        logits = torch.logit(cutoff / bound)
        if not torch.isfinite(logits):
            raise ValueError("Initial cutoff cannot be represented by finite logits")
        return logits

    @staticmethod
    def value(logits: Tensor, bound: Tensor | int) -> Tensor:
        return bound * logits.sigmoid()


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
        cutoff_bound: float | None = None,
    ):
        """Initialize frozen factors and the selected gate parameterization.

        Args:
            U: Left singular vectors, shape (out_features, r), with orthonormal
                columns. Supplied bases are assumed orthonormal, not checked.
            s: Nonnegative, descending singular values, shape (r,), where
                r = min(out_features, in_features) must be positive.
            Vh: Transposed right singular vectors, shape (r, in_features),
                with orthonormal rows. The weight orientation is U diag(s) Vh.
            bias: Optional original bias, shape (out_features,), kept frozen.
                Factors and bias must be finite float32/float64 tensors sharing
                a dtype and device; each is copied and detached.
            formulation: Either "independent" (one logit per component) or
                "cutoff" (one logit controlling a smooth spectral prefix).
            initial_gates: Independent-only scalar or rank-length vector of
                finite values strictly inside (0, 1), converted to logits.
                Required for independent gates; omit for cutoff gates.
            initial_cutoff: Cutoff-only finite scalar strictly inside (0, C),
                converted to the logit determining c = C sigmoid(b).
                Required for cutoff gates; omit for independent gates.
            cutoff_bound: Optional fixed C, explicitly saved in version-2
                checkpoints. Omission preserves the legacy C = r + 1 mapping.
            temperature: Cutoff-only finite positive scalar T in
                g_i = sigmoid((c - i) / T), with i indexed from 1 through r.
                Required for cutoff gates and stored as a frozen buffer.

        Raises:
            ValueError: If dimensions, tensor values, formulation, or gate
                initialization violate the requirements above. Values are
                validated in the factors' dtype and are never clipped.
        """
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
        self._all_open = False

        if formulation == "independent":
            if (
                initial_gates is None
                or initial_cutoff is not None
                or temperature is not None
                or cutoff_bound is not None
            ):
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
            if temp.ndim != 0 or not torch.isfinite(temp) or not temp > 0:
                raise ValueError("Temperature must be finite and positive")
            bound = U.new_tensor(rank + 1 if cutoff_bound is None else cutoff_bound)
            logits = BoundedCutoff.initial_logit(cutoff, bound)
            self.gate_logits = nn.Parameter(logits)
            self.register_buffer("temperature", temp)
            if cutoff_bound is not None:
                self.register_buffer("cutoff_bound", bound)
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
    def cutoff(self) -> Tensor:
        """Return the differentiable cutoff; raise ValueError for independent gates."""
        if self.formulation != "cutoff":
            raise ValueError("cutoff is only defined for the cutoff formulation")
        return BoundedCutoff.value(
            self.gate_logits, getattr(self, "cutoff_bound", self.s.numel() + 1)
        )

    @property
    def gates(self) -> Tensor:
        """Differentiable vector in original singular-value order."""
        if self._all_open:
            return torch.ones(self.s.numel(), dtype=self.s.dtype, device=self.s.device)
        if self.formulation == "independent":
            return self.gate_logits.sigmoid()
        indices = torch.arange(1, self.s.numel() + 1, device=self.s.device, dtype=self.s.dtype)
        return torch.sigmoid((self.cutoff - indices) / self.temperature)

    @contextmanager
    def all_open(self):
        """Temporarily set every gate to one to check reconstruction of the source layer.

        Forward still uses the SVD factors, but gate logits do not affect its
        output inside this context. Exiting restores the learned gate values,
        including after an exception. Logit parameters are never modified.
        Nesting this context on the same layer raises RuntimeError.
        """
        if self._all_open:
            raise RuntimeError("all_open is already active")
        self._all_open = True
        try:
            yield self
        finally:
            self._all_open = False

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
            "version": 2 if hasattr(self, "cutoff_bound") else 1,
            "formulation": self.formulation,
            "state_dict": {key: value.detach().clone() for key, value in self.state_dict().items()},
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping) -> "SpectralLinear":
        """Restore without the source layer or a new SVD; use torch.load map_location."""
        if checkpoint["version"] not in (1, 2):
            raise ValueError("Unsupported SpectralLinear checkpoint version")
        state = checkpoint["state_dict"]
        if (checkpoint["version"] == 2) != ("cutoff_bound" in state):
            raise ValueError("Cutoff bound and checkpoint version disagree")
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
        if checkpoint["version"] == 2:
            if formulation != "cutoff":
                raise ValueError("Extended cutoff checkpoint requires cutoff formulation")
            options.update(
                initial_cutoff=state["cutoff_bound"].item() / 2,
                cutoff_bound=state["cutoff_bound"].item(),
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
