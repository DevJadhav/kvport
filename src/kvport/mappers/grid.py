"""2 directions × 3 core transports × 6 k = 36 toy ridge bundles (CPU fixture)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kvport.mappers.bundle import MapperBundle, save_bundle
from kvport.mappers.layer_select import K_GRID

DIRECTIONS: tuple[str, ...] = (
    "qwen3_8b_base_to_llama31_8b",
    "llama31_8b_to_qwen3_8b_base",
)
# Same-family baseline: how lossy is the k=12 endpoint ridge pipeline itself, with
# no family/tokenizer gap. Endpoint-only, k=12-only, and not part of the transfer decision.
CONTROL_DIRECTIONS: tuple[str, ...] = (
    "qwen3_8b_base_to_qwen3_8b_base",
    "llama31_8b_to_llama31_8b",
)
CORE_TRANSPORTS: tuple[str, ...] = ("endpoint", "index_aligned", "none")


def bundle_stem(direction: str, transport: str, k: int | str) -> str:
    return f"{direction}__{transport}__k{k}"


def build_toy_bundle(*, k: int | str, transport: str, direction: str) -> MapperBundle:
    k_int = 2 if k == "all" else int(k)
    d_in, d_out = max(k_int, 1) * 2, 4
    b = MapperBundle(
        k=k_int,
        feature_layout_hash="toy-layout",
        lambda_=0.01,
        transport=transport,
        model_revisions={"direction": direction},
        d_in=d_in,
        d_out=d_out,
        l_t=1,
        h_t=1,
    )
    w = np.eye(d_out, d_in, dtype=np.float32)
    b.add(0, 0, "K", w, np.zeros(d_out, dtype=np.float32))
    b.add(0, 0, "V", w.copy(), np.zeros(d_out, dtype=np.float32))
    return b


def write_36_toy_bundles(dest: Path) -> dict[str, str]:
    """Write 36 sha-tagged toy bundles. Not live 8B fits."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    for direction in DIRECTIONS:
        for transport in CORE_TRANSPORTS:
            for k in K_GRID:
                stem = bundle_stem(direction, transport, k)
                bundle = build_toy_bundle(k=k, transport=transport, direction=direction)
                sha = save_bundle(bundle, dest / stem)
                shas[stem] = sha
    if len(shas) != 36:
        raise RuntimeError(f"expected 36 bundles, got {len(shas)}")
    return shas
