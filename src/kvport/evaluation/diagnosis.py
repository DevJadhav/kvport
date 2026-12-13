"""D1–D3 hybrid caches. Native except a mapped layer band or suffix window."""

from __future__ import annotations

from typing import Any

from torch import Tensor

BAND = 8
WINDOWS = (64, 256)


def layer_bands(n_layers: int, width: int = BAND) -> list[tuple[int, int]]:
    if n_layers < 1 or width < 1:
        raise ValueError("n_layers and width must be >= 1")
    out: list[tuple[int, int]] = []
    start = 0
    while start < n_layers:
        end = min(start + width, n_layers)
        out.append((start, end))
        start = end
    return out


def mix_layer_band(native: Tensor, mapped: Tensor, start: int, end: int) -> Tensor:
    """Replace target layers [start:end) with mapped KV; keep the rest native."""
    if native.shape != mapped.shape:
        raise ValueError(f"shape mismatch {tuple(native.shape)} vs {tuple(mapped.shape)}")
    n = int(native.shape[0])
    if not (0 <= start < end <= n):
        raise ValueError(f"band [{start},{end}) outside [0,{n})")
    out = native.clone()
    out[start:end] = mapped[start:end]
    return out


def mix_position_window(native: Tensor, mapped: Tensor, last_n: int) -> Tensor:
    """Replace the last `last_n` time steps with mapped KV (D2)."""
    if native.shape != mapped.shape:
        raise ValueError(f"shape mismatch {tuple(native.shape)} vs {tuple(mapped.shape)}")
    t = int(native.shape[-2])
    n = min(int(last_n), t)
    if n < 1:
        raise ValueError("last_n must be >= 1")
    out = native.clone()
    out[..., -n:, :] = mapped[..., -n:, :]
    return out


def kl_loss_share(nll_band: float, nll_full: float, nll_native: float) -> float:
    """Fraction of full-map NLL gap vs native that this hybrid accounts for."""
    denom = float(nll_full) - float(nll_native)
    if abs(denom) < 1e-8:
        return float("nan")
    return (float(nll_band) - float(nll_native)) / denom


def dominant_band(shares: dict[str, float], threshold: float = 0.5) -> str | None:
    named = [(k, v) for k, v in shares.items() if v == v and v > threshold]
    if not named:
        return None
    named.sort(key=lambda kv: kv[1], reverse=True)
    return named[0][0]


def render_layer_band_report(
    *, rows: list[dict[str, Any]], d3: dict[str, Any] | None = None
) -> str:
    from datetime import UTC, datetime

    lines = [
        "# Layer-band diagnosis",
        "",
        f"signed_at: {datetime.now(UTC).isoformat()}",
        "hand_set: false",
        "",
    ]
    shares: dict[str, list[float]] = {}
    for row in rows:
        cond = str(row.get("condition") or "")
        if not cond.startswith("d1_band_"):
            continue
        share = kl_loss_share(
            float(row["nll_cand"]),
            float(row["nll_full"]),
            float(row["nll_native"]),
        )
        shares.setdefault(cond, []).append(share)
    mean_share = {k: float(sum(v) / len(v)) for k, v in shares.items() if v}
    top = dominant_band(mean_share)
    lines.append("## D1 layer bands")
    for k, v in sorted(mean_share.items()):
        lines.append(f"- {k}: mean_kl_loss_share={v:.4g}")
    lines.append("")
    lines.append(f"dominant_band_gt_50pct: {top or 'none'}")
    lines.append("")
    lines.append("## D2 position windows")
    for win in WINDOWS:
        sub = [r for r in rows if r.get("condition") == f"d2_last_{win}"]
        if not sub:
            continue
        mean_c = sum(float(r["nll_cand"]) for r in sub) / len(sub)
        mean_n = sum(float(r["nll_native"]) for r in sub) / len(sub)
        lines.append(f"- last_{win}: n={len(sub)} mean_nll={mean_c:.4g} mean_native={mean_n:.4g}")
    lines.append("")
    lines.append("## D3 same-family Base→Instruct")
    if d3:
        lines.append(f"- status: {d3.get('status')}")
        lines.append(f"- n: {d3.get('n')}")
        lines.append(f"- mean_native_minus_ceil: {d3.get('mean_native_minus_ceil')}")
        lines.append(f"- mean_cand_minus_floor: {d3.get('mean_cand_minus_floor')}")
        lines.append(f"- d3_credible: {d3.get('d3_credible')}")
    else:
        lines.append("- status: MISSING")
    lines.append("")
    lines.append("")
    return "\n".join(lines)
