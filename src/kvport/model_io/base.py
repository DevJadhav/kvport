"""Frozen model adapters. Geometry is asserted at load; no silent substitution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn

from kvport.config import ModelConfig
from kvport.rope.base import apply_rotary, toy_cos_sin
from kvport.transport.utf8 import spans_from_char_offsets
from kvport.types import CanonicalCache, FrozenModelAdapter, TokenGrid


class GeometryError(RuntimeError):
    pass


class PaddingError(ValueError):
    pass


Q_HOOK_MAX_M = 64


def reshape_q_hook(raw: Tensor, n_query_heads: int, head_dim: int) -> Tensor:
    """q_proj [L, B, m, H_q*D] → [L, H_q, m, D] when B=1, else [L, B, H_q, m, D]."""
    if raw.ndim != 4:
        raise GeometryError(f"q hook must be [L,B,m,H*D], got {tuple(raw.shape)}")
    layers, batch, m, hd = raw.shape
    if m > Q_HOOK_MAX_M:
        raise GeometryError(f"q hook m={m} exceeds {Q_HOOK_MAX_M}")
    if hd != n_query_heads * head_dim:
        raise GeometryError(f"q hook last dim {hd} != {n_query_heads}*{head_dim}")
    shaped = raw.view(layers, batch, m, n_query_heads, head_dim).permute(0, 1, 3, 2, 4).contiguous()
    if batch == 1:
        return shaped[:, 0]
    return shaped


def assert_geometry(cfg: ModelConfig, hf_config: Any) -> None:
    hf_config = getattr(hf_config, "text_config", None) or hf_config
    mapping = {
        "expected_layers": "num_hidden_layers",
        "expected_kv_heads": "num_key_value_heads",
        "expected_query_heads": "num_attention_heads",
        "expected_hidden_size": "hidden_size",
        "expected_rope_theta": "rope_theta",
    }
    for ours, theirs in mapping.items():
        got = getattr(hf_config, theirs, None)
        want = getattr(cfg, ours)
        if got is not None and got != want and abs(float(got) - float(want)) > 1e-6:
            raise GeometryError(f"{cfg.repo_id} {theirs}={got} != {want}")
    head_dim = getattr(hf_config, "head_dim", None)
    if head_dim is None:
        head_dim = hf_config.hidden_size // hf_config.num_attention_heads
    if int(head_dim) != cfg.expected_head_dim:
        raise GeometryError(f"head_dim {head_dim} != {cfg.expected_head_dim}")
    _assert_rope_scaling(cfg, hf_config)


def _assert_rope_scaling(cfg: ModelConfig, hf_config: Any) -> None:
    from kvport.rope.base import RopeError
    from kvport.rope.llama import assert_llama3_rope_scaling
    from kvport.rope.ministral import assert_ministral_rope_scaling
    from kvport.rope.qwen import assert_qwen3_rope_scaling

    hf_scaling = getattr(hf_config, "rope_scaling", None)
    repo = cfg.repo_id.lower()
    try:
        if "llama" in repo:
            assert_llama3_rope_scaling(cfg.rope_scaling or {}, hf_scaling)
        elif "qwen" in repo:
            assert_qwen3_rope_scaling(hf_scaling)
        elif "ministral" in repo:
            assert_ministral_rope_scaling(cfg.rope_scaling or {}, hf_scaling)
        elif hf_scaling != cfg.rope_scaling:
            raise GeometryError(
                f"unknown model family for {cfg.repo_id!r}; "
                f"rope_scaling {hf_scaling!r} != configured {cfg.rope_scaling!r}"
            )
    except RopeError as exc:
        raise GeometryError(str(exc)) from exc


class _QProjHook:
    """Captures each layer's q_proj output (pre-rope, pre-head-reshape) via forward hooks."""

    def __init__(self) -> None:
        self.outputs: list[Tensor] = []

    def attach(self, model: Any) -> list[Any]:
        handles = []
        for layer in model.model.layers:
            q_proj = layer.self_attn.q_proj

            def _hook(_module: Any, _inputs: Any, output: Tensor) -> None:
                self.outputs.append(output.detach())

            handles.append(q_proj.register_forward_hook(_hook))
        return handles

    def gather(self, q_positions: Tensor) -> Tensor:
        if q_positions.numel() > Q_HOOK_MAX_M:
            raise GeometryError(f"q hook m={q_positions.numel()} exceeds {Q_HOOK_MAX_M}")
        pos = q_positions.to(device=self.outputs[0].device, dtype=torch.int64)
        per_layer = [o.index_select(dim=-2, index=pos) for o in self.outputs]
        return torch.stack(per_layer, dim=0).to(torch.bfloat16)


class _KRawHook:
    """Captures each layer's k_norm INPUT via forward pre-hooks: K after k_proj+head
    reshape but before QK-norm and before RoPE (Qwen3 applies norm, then RoPE:
    ``k_norm(k_proj(h).view(B,T,H,D)).transpose(1,2)`` then ``apply_rotary_pos_emb``).
    Diagnostic-only — never used by the frozen capture() path, since a real served
    KV cache is always post-norm."""

    def __init__(self) -> None:
        self.inputs: list[Tensor] = []

    def attach(self, model: Any) -> list[Any]:
        handles = []
        for i, layer in enumerate(model.model.layers):
            k_norm = getattr(layer.self_attn, "k_norm", None)
            if k_norm is None:
                raise GeometryError(f"layer {i}: self_attn has no k_norm; not a QK-norm model")

            def _hook(_module: Any, inputs: tuple[Tensor, ...]) -> None:
                self.inputs.append(inputs[0].detach())

            handles.append(k_norm.register_forward_pre_hook(_hook))
        return handles

    def gather(self) -> Tensor:
        """[L, B, T, H_kv, D] pre-norm, pre-RoPE K, one entry per layer in forward order."""
        return torch.stack(self.inputs, dim=0)


def capture_raw_k(model: Any, ids: Tensor) -> Tensor:
    """Diagnostic-only: pre-QK-norm, pre-RoPE content K per layer, batch=1.

    Returns [L, H_kv, T, D]. Unlike ``capture()``, this never touches the frozen
    production path — it exists to test whether a mapper fit on Qwen's raw
    (unnormalized) K recovers a non-normalizing receiver's K better than the
    normally-cached post-norm K does.
    """
    hook = _KRawHook()
    handles = hook.attach(model)
    try:
        with torch.no_grad():
            model(ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    raw = hook.gather()  # [L, B, T, H_kv, D]
    if raw.shape[1] != 1:
        raise GeometryError(f"capture_raw_k requires batch=1, got batch={raw.shape[1]}")
    return raw[:, 0].permute(0, 2, 1, 3).contiguous()  # [L, H_kv, T, D]


def qk_norm_gamma_stats(model: Any) -> list[dict[str, float]]:
    """Per-layer k_norm.weight (the RMSNorm's learned per-dim scale, gamma) uniformity.

    RMSNorm divides out a per-token/per-head scalar (rms(K_raw)) that a post-norm
    cache never stores again, then reweights each dim by gamma. If gamma is close
    to a uniform scalar, the *only* thing QK-norm discards is that one scalar; if
    gamma varies a lot across dims, the loss is less cleanly characterized. cv
    (coefficient of variation) near 0 means "near-scalar"; the coefficient grows as
    gamma departs from a single scale factor.
    """
    stats = []
    for i, layer in enumerate(model.model.layers):
        gamma = layer.self_attn.k_norm.weight.detach().float().cpu()
        g_abs = gamma.abs()
        mean = float(g_abs.mean())
        std = float(g_abs.std())
        stats.append(
            {
                "layer": i,
                "mean_abs": mean,
                "std_abs": std,
                "cv": std / mean if mean > 1e-8 else float("nan"),
                "min": float(gamma.min()),
                "max": float(gamma.max()),
            }
        )
    return stats


@dataclass
class LoadedModel:
    cfg: ModelConfig
    model: Any
    tokenizer: Any


class HuggingFaceAdapter(FrozenModelAdapter):
    def __init__(self, loaded: LoadedModel):
        self.loaded = loaded
        self.forward_count = 0

    def tokenize(self, text: str) -> TokenGrid:
        from kvport.transport.utf8 import tokenize_with_hf

        return tokenize_with_hf(self.loaded.tokenizer, text, self.loaded.cfg.tokenizer_revision)

    def rotary_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        from kvport.rope.base import rotary_from_module

        layer0 = self.loaded.model.model.layers[0].self_attn
        rotary = getattr(layer0, "rotary_emb", None) or getattr(
            self.loaded.model.model, "rotary_emb", None
        )
        if rotary is None:
            raise GeometryError("no rotary_emb on model")
        return rotary_from_module(rotary, positions)

    def capture(self, grid: TokenGrid, q_positions: Tensor | None = None) -> CanonicalCache:
        model = self.loaded.model
        ids = grid.token_ids
        pad_id = getattr(self.loaded.tokenizer, "pad_token_id", None)
        if ids.shape[0] > 1 and pad_id is not None and bool((ids == pad_id).any()):
            raise PaddingError("right-padding is rejected; capture batch-1 or packed sequences")
        # Batched GEMMs in bf16 are not shape-invariant at 2e-3. The contract requires
        # batch-8 K/V to match batch-1; serialize rows so each forward is B=1.
        if ids.shape[0] > 1:
            rows = [
                self.capture(row_grid(grid, b), q_positions=q_positions)
                for b in range(ids.shape[0])
            ]
            kv = torch.cat([r.kv for r in rows], dim=2)
            sampled_q = None
            if q_positions is not None:
                sampled_q = torch.stack(
                    [r.sampled_q for r in rows if r.sampled_q is not None], dim=1
                )
            return CanonicalCache(
                kv=kv,
                rope_applied=True,
                grid=grid,
                manifest_hash="",
                capture_point=self.loaded.cfg.capture_point,
                model_revision=self.loaded.cfg.revision,
                sampled_q=sampled_q,
            )
        ids = ids.to(device=next(model.parameters()).device)
        q_hook = _QProjHook()
        handles = q_hook.attach(model) if q_positions is not None else []
        try:
            out = model(ids, use_cache=True, output_hidden_states=False)
        finally:
            for h in handles:
                h.remove()
        pkv = out.past_key_values
        pairs = []
        for layer in range(self.loaded.cfg.expected_layers):
            k, v = _layer_kv(pkv, layer)
            pairs.append((k.detach().cpu(), v.detach().cpu()))
        from kvport.cache_contract.adapters import layer_pairs_to_joint

        kv = layer_pairs_to_joint(pairs)
        if kv.dtype not in (torch.float32, torch.bfloat16):
            kv = kv.to(torch.bfloat16)
        sampled_q = None
        if q_positions is not None:
            sampled_q = reshape_q_hook(
                q_hook.gather(q_positions),
                self.loaded.cfg.expected_query_heads,
                self.loaded.cfg.expected_head_dim,
            )
        return CanonicalCache(
            kv=kv,
            rope_applied=True,
            grid=grid,
            manifest_hash="",
            capture_point=self.loaded.cfg.capture_point,
            model_revision=self.loaded.cfg.revision,
            sampled_q=sampled_q,
        )

    def bootstrap(self, prefix: CanonicalCache, token_id: Tensor) -> tuple[Tensor, CanonicalCache]:
        from kvport.cache_contract.adapters import layer_pairs_to_joint, to_past_key_values

        model = self.loaded.model
        device = next(model.parameters()).device
        past_len = int(prefix.kv.shape[-2])
        pkv = to_past_key_values(prefix, device=device)
        tok = token_id.to(device=device).reshape(1, 1)
        kwargs = decode_step_kwargs(past_len, device)
        # Prefill uses no 2D mask; passing ones here selects a different causal-mask
        # kernel than uninterrupted forward. Keep position_ids / cache_position only.
        kwargs.pop("attention_mask", None)
        self.forward_count = 0
        self.forward_count += 1
        out = model(
            tok,
            past_key_values=pkv,
            use_cache=True,
            **kwargs,
        )
        new_pairs = [
            _layer_kv(out.past_key_values, layer)
            for layer in range(self.loaded.cfg.expected_layers)
        ]
        new_kv = layer_pairs_to_joint(new_pairs)
        cache = CanonicalCache(
            kv=new_kv,
            rope_applied=True,
            grid=prefix.grid,
            manifest_hash="",
            capture_point=prefix.capture_point,
            model_revision=prefix.model_revision,
        )
        return out.logits, cache

    def native_prefill(self, token_id: Tensor) -> tuple[Tensor, CanonicalCache]:
        """Fallback for an empty prefix: an ordinary one-token forward, no past cache."""
        from kvport.cache_contract.adapters import layer_pairs_to_joint

        model = self.loaded.model
        device = next(model.parameters()).device
        tok = token_id.to(device=device).reshape(1, 1)
        self.forward_count = 0
        self.forward_count += 1
        out = model(tok, use_cache=True)
        pairs = [
            _layer_kv(out.past_key_values, layer)
            for layer in range(self.loaded.cfg.expected_layers)
        ]
        kv = layer_pairs_to_joint(pairs)
        if kv.dtype not in (torch.float32, torch.bfloat16):
            kv = kv.to(torch.bfloat16)
        grid = TokenGrid(
            token_ids=tok.cpu(),
            byte_spans=torch.full((1, 1, 2), -1, dtype=torch.int64),
            special_mask=torch.zeros(1, 1, dtype=torch.bool),
            position_ids=torch.zeros(1, 1, dtype=torch.int64),
            tokenizer_revision=self.loaded.cfg.tokenizer_revision,
        )
        cache = CanonicalCache(
            kv=kv,
            rope_applied=True,
            grid=grid,
            manifest_hash="",
            capture_point=self.loaded.cfg.capture_point,
            model_revision=self.loaded.cfg.revision,
        )
        return out.logits, cache


def row_grid(grid: TokenGrid, b: int) -> TokenGrid:
    """Slice one batch row; capture serializes B>1 through this."""
    return replace(
        grid,
        token_ids=grid.token_ids[b : b + 1],
        byte_spans=grid.byte_spans[b : b + 1],
        special_mask=grid.special_mask[b : b + 1],
        position_ids=grid.position_ids[b : b + 1],
    )


def _layer_kv(pkv: Any, layer: int) -> tuple[Tensor, Tensor]:
    key_cache = getattr(pkv, "key_cache", None)
    if isinstance(key_cache, list) and len(key_cache) > layer:
        key = key_cache[layer]
        if torch.is_tensor(key) and key.numel() > 0:
            return key, pkv.value_cache[layer]
    layers = getattr(pkv, "layers", None)
    if layers is not None and len(layers) > layer:
        layer_obj = layers[layer]
        keys = getattr(layer_obj, "keys", None)
        vals = getattr(layer_obj, "values", None)
        if torch.is_tensor(keys) and torch.is_tensor(vals):
            return keys, vals
    return pkv[layer][0], pkv[layer][1]


def last_logit_kwargs(model: Any | None = None) -> dict[str, int]:
    """Project only the last position through the lm_head ([1,d]×[d,V], matching decode)."""
    import inspect

    fn = getattr(model, "forward", None) if model is not None else None
    if fn is None:
        try:
            from transformers import PreTrainedModel

            fn = PreTrainedModel.forward
        except ImportError:
            return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "logits_to_keep" in params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": 1}
    return {"num_logits_to_keep": 1}


def forward_last_logit(model: Any, *args: Any, **kwargs: Any) -> Any:
    """Call `model` requesting only the last logit; fall back if the kwarg is unknown."""
    extra = last_logit_kwargs(model)
    if extra:
        try:
            return model(*args, **kwargs, **extra)
        except TypeError:
            pass
    for fallback in ({"logits_to_keep": 1}, {"num_logits_to_keep": 1}, {}):
        if fallback == extra:
            continue
        try:
            return model(*args, **kwargs, **fallback)
        except TypeError:
            continue
    return model(*args, **kwargs)


def decode_step_kwargs(past_len: int, device: torch.device) -> dict[str, Tensor]:
    """RoPE/cache indices for a one-token bootstrap at position `past_len`."""
    return {
        "position_ids": torch.tensor([[past_len]], device=device, dtype=torch.long),
        "cache_position": torch.arange(past_len, past_len + 1, device=device),
        "attention_mask": torch.ones(1, past_len + 1, device=device, dtype=torch.long),
    }


def load_hf(
    cfg: ModelConfig,
    device: str = "cpu",
    *,
    assert_warm_s: float | None = None,
    torch_dtype: torch.dtype | None = None,
    attn_implementation: str | None = None,
    device_map: str | None = None,
) -> HuggingFaceAdapter:
    import time

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from kvport.hf_access import hf_token

    token = hf_token()
    auth: dict[str, Any] = {"token": token} if token else {}
    dtype = torch.bfloat16 if torch_dtype is None else torch_dtype
    attn = attn_implementation or cfg.attention_backend
    t0 = time.perf_counter()
    hf_cfg = AutoConfig.from_pretrained(cfg.repo_id, revision=cfg.revision, **auth)
    assert_geometry(cfg, hf_cfg)
    tok = AutoTokenizer.from_pretrained(
        cfg.tokenizer_repo_id, revision=cfg.tokenizer_revision, **auth
    )
    extra: dict[str, Any] = {"device_map": device_map} if device_map else {}
    model = AutoModelForCausalLM.from_pretrained(
        cfg.repo_id,
        revision=cfg.revision,
        torch_dtype=dtype,
        attn_implementation=attn,
        **extra,
        **auth,
    )
    model.eval()
    if device_map is None:
        model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    assert_qk_norm_capture_point(cfg, model)
    _assert_family_conventions(cfg, model, tok)
    elapsed = time.perf_counter() - t0
    if assert_warm_s is not None and elapsed > assert_warm_s:
        raise GeometryError(f"{cfg.repo_id} warm load {elapsed:.1f}s exceeds {assert_warm_s}s")
    return HuggingFaceAdapter(LoadedModel(cfg=cfg, model=model, tokenizer=tok))


def assert_bos_matches(cfg: ModelConfig, tokenizer: Any) -> None:
    """cfg.adds_bos must match what the tokenizer actually does — no silent BOS drift."""
    enc = tokenizer("x", add_special_tokens=True)
    ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
    has_bos = bool(ids) and tokenizer.bos_token_id is not None and ids[0] == tokenizer.bos_token_id
    if cfg.adds_bos and not has_bos:
        raise GeometryError(f"{cfg.repo_id}: adds_bos=True but tokenizer does not prepend BOS")
    if not cfg.adds_bos and has_bos:
        raise GeometryError(
            f"{cfg.repo_id}: adds_bos=False but tokenizer prepends BOS unexpectedly"
        )


def _assert_family_conventions(cfg: ModelConfig, model: Any, tokenizer: Any) -> None:
    from kvport.model_io.llama import assert_llama_bos
    from kvport.model_io.ministral import assert_ministral_bos, assert_ministral_text_only
    from kvport.model_io.qwen import assert_qwen_bos

    repo = cfg.repo_id.lower()
    if "llama" in repo:
        assert_llama_bos(cfg, tokenizer)
    elif "qwen" in repo:
        assert_qwen_bos(cfg, tokenizer)
    elif "ministral" in repo:
        assert_ministral_bos(cfg, tokenizer)
        assert_ministral_text_only(cfg, model)
    else:
        assert_bos_matches(cfg, tokenizer)


def assert_qk_norm_capture_point(cfg: ModelConfig, model: Any) -> None:
    """capture_point (post_rope vs post_qk_norm_post_rope) must match what the loaded
    model's attention layers actually do: no silent mismatch between config and weights."""
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        has_norm = hasattr(attn, "q_norm") and hasattr(attn, "k_norm")
        if cfg.qk_norm and not has_norm:
            raise GeometryError(
                f"{cfg.repo_id} layer {i}: capture_point={cfg.capture_point!r} requires "
                "qk_norm, but self_attn has no q_norm/k_norm modules"
            )
        if not cfg.qk_norm and has_norm:
            raise GeometryError(
                f"{cfg.repo_id} layer {i}: capture_point={cfg.capture_point!r} expects plain "
                "RoPE capture, but self_attn unexpectedly has q_norm/k_norm modules"
            )


class ToyTokenizer:
    """Byte-level toy tokenizer: one token (id 1..255) per UTF-8 byte; id 0 is BOS if adds_bos."""

    def __init__(self, adds_bos: bool = False, revision: str = "toyrev01"):
        self.adds_bos = adds_bos
        self.revision = revision
        self.bos_token_id = 0 if adds_bos else None
        self.eos_token_id = None
        self.pad_token_id = None
        self.vocab_size = 256

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list]:
        raw = text.encode("utf-8")
        ids = list(raw)
        # char offsets: map each byte back to its containing char (identity for ASCII)
        # For multibyte, each byte still needs a char span; HF uses char offsets covering the char.
        # Offsets cover the character that owns the first byte of the token.
        char_of_byte: list[int] = []
        for ci, ch in enumerate(text):
            n = len(ch.encode("utf-8"))
            for _ in range(n):
                char_of_byte.append(ci)
        offsets = [(char_of_byte[i], char_of_byte[i] + 1) for i in range(len(raw))]
        if self.adds_bos:
            ids = [0] + ids
            offsets = [(0, 0)] + offsets
        return {"input_ids": ids, "offset_mapping": offsets}


class ToyTransformer(nn.Module):
    """Tiny rotary decoder for CPU oracles. Geometry: L=2, H_kv=2, D=8, vocab=256."""

    def __init__(
        self,
        *,
        n_layers: int = 2,
        n_heads: int = 2,
        dim: int = 8,
        vocab: int = 256,
        theta: float = 10000.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dim = dim
        self.theta = theta
        self.embed = nn.Embedding(vocab, n_heads * dim)
        self.w_q = nn.ModuleList(
            [nn.Linear(n_heads * dim, n_heads * dim, bias=False) for _ in range(n_layers)]
        )
        self.w_k = nn.ModuleList(
            [nn.Linear(n_heads * dim, n_heads * dim, bias=False) for _ in range(n_layers)]
        )
        self.w_v = nn.ModuleList(
            [nn.Linear(n_heads * dim, n_heads * dim, bias=False) for _ in range(n_layers)]
        )
        self.w_o = nn.ModuleList(
            [nn.Linear(n_heads * dim, n_heads * dim, bias=False) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(n_heads * dim, vocab, bias=False)
        self.forward_count = 0
        self.captured_q_raw: list[Tensor] = []  # per-layer q_proj output, pre-rope pre-reshape

    def rotary(self, t: int, device: torch.device) -> tuple[Tensor, Tensor]:
        pos = torch.arange(t, device=device)
        return toy_cos_sin(pos, self.dim, self.theta, device=device)

    def _attn(
        self, x: Tensor, layer: int, past_k: Tensor | None, past_v: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        b, t, _ = x.shape
        h, d = self.n_heads, self.dim
        q_raw = self.w_q[layer](x)
        self.captured_q_raw.append(q_raw.detach())
        q = q_raw.view(b, t, h, d).transpose(1, 2)
        k = self.w_k[layer](x).view(b, t, h, d).transpose(1, 2)
        v = self.w_v[layer](x).view(b, t, h, d).transpose(1, 2)
        start = 0 if past_k is None else past_k.shape[-2]
        cos, sin = toy_cos_sin(
            torch.arange(start, start + t, device=x.device), d, self.theta, device=x.device
        )
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        if past_k is not None:
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)  # type: ignore[arg-type]
        att = torch.matmul(q, k.transpose(-2, -1)) / (d**0.5)
        t_q, t_k = q.shape[-2], k.shape[-2]
        causal = torch.tril(torch.ones(t_q, t_k, device=x.device, dtype=torch.bool))
        if t_k > t_q:
            causal = torch.ones(t_q, t_k, device=x.device, dtype=torch.bool)
            causal[:, : t_k - t_q] = True
            causal[:, t_k - t_q :] = torch.tril(
                torch.ones(t_q, t_q, device=x.device, dtype=torch.bool)
            )
        att = att.masked_fill(~causal, torch.finfo(att.dtype).min)
        w = torch.softmax(att, dim=-1)
        y = torch.matmul(w, v).transpose(1, 2).reshape(b, t, h * d)
        return self.w_o[layer](y), k, v

    def forward(
        self,
        input_ids: Tensor,
        past_key_values: list[tuple[Tensor, Tensor]] | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> Any:
        self.forward_count += 1
        self.captured_q_raw = []
        x = self.embed(input_ids)
        presents = []
        for layer in range(self.n_layers):
            pk = pv = None
            if past_key_values is not None:
                pk, pv = past_key_values[layer]
            y, k, v = self._attn(x, layer, pk, pv)
            x = x + y
            presents.append((k, v))
        logits = self.lm_head(x)

        class Out:
            pass

        out = Out()
        out.logits = logits
        out.past_key_values = presents
        return out


class ToyAdapter(FrozenModelAdapter):
    def __init__(self, *, adds_bos: bool = False, seed: int = 0, theta: float = 10000.0):
        g = torch.Generator().manual_seed(seed)
        self.model = ToyTransformer(theta=theta)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            for p in self.model.parameters():
                p.normal_(generator=g, std=0.02)
        self.tokenizer = ToyTokenizer(adds_bos=adds_bos)
        self.cfg_revision = "toyrev01"
        self.adds_bos = adds_bos
        self.capture_point = "post_rope"

    def tokenize(self, text: str) -> TokenGrid:
        enc = self.tokenizer(text)
        special = [False] * len(enc["input_ids"])
        if self.adds_bos:
            special[0] = True
        return spans_from_char_offsets(
            text,
            enc["input_ids"],
            enc["offset_mapping"],
            special_mask=special,
            tokenizer_revision=self.cfg_revision,
        )

    def rotary_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        return toy_cos_sin(positions, self.model.dim, self.model.theta, device=positions.device)

    def capture(self, grid: TokenGrid, q_positions: Tensor | None = None) -> CanonicalCache:
        self.model.forward_count = 0
        out = self.model(grid.token_ids, use_cache=True)
        from kvport.cache_contract.adapters import layer_pairs_to_joint

        kv = layer_pairs_to_joint(list(out.past_key_values))
        sampled_q = None
        if q_positions is not None:
            if q_positions.numel() > Q_HOOK_MAX_M:
                raise GeometryError(f"q hook m={q_positions.numel()} exceeds {Q_HOOK_MAX_M}")
            pos = q_positions.to(dtype=torch.int64)
            per_layer = [q.index_select(dim=-2, index=pos) for q in self.model.captured_q_raw]
            raw_q = torch.stack(per_layer, dim=0).to(torch.bfloat16)
            sampled_q = reshape_q_hook(raw_q, self.model.n_heads, self.model.dim)
        return CanonicalCache(
            kv=kv,
            rope_applied=True,
            grid=grid,
            manifest_hash="toy",
            capture_point=self.capture_point,
            model_revision=self.cfg_revision,
            sampled_q=sampled_q,
        )

    def bootstrap(self, prefix: CanonicalCache, token_id: Tensor) -> tuple[Tensor, CanonicalCache]:
        from kvport.cache_contract.adapters import joint_to_layer_pairs, layer_pairs_to_joint

        pairs = joint_to_layer_pairs(prefix.kv)
        tok = token_id.reshape(1, 1)
        self.model.forward_count = 0
        out = self.model(tok, past_key_values=pairs, use_cache=True)
        cache = CanonicalCache(
            kv=layer_pairs_to_joint(list(out.past_key_values)),
            rope_applied=True,
            grid=prefix.grid,
            manifest_hash="toy",
            capture_point=prefix.capture_point,
            model_revision=prefix.model_revision,
        )
        return out.logits, cache

    def native_prefill(self, token_id: Tensor) -> tuple[Tensor, CanonicalCache]:
        """Fallback for an empty prefix: an ordinary one-token forward, no past cache."""
        from kvport.cache_contract.adapters import layer_pairs_to_joint

        tok = token_id.reshape(1, 1)
        self.model.forward_count = 0
        out = self.model(tok, use_cache=True)
        grid = TokenGrid(
            token_ids=tok,
            byte_spans=torch.full((1, 1, 2), -1, dtype=torch.int64),
            special_mask=torch.zeros(1, 1, dtype=torch.bool),
            position_ids=torch.zeros(1, 1, dtype=torch.int64),
            tokenizer_revision=self.cfg_revision,
        )
        cache = CanonicalCache(
            kv=layer_pairs_to_joint(list(out.past_key_values)),
            rope_applied=True,
            grid=grid,
            manifest_hash="toy",
            capture_point=self.capture_point,
            model_revision=self.cfg_revision,
        )
        return out.logits, cache
