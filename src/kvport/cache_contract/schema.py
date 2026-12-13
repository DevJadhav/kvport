"""Executable ABI invariant list (mirrors specs/cache_abi_v0.1.yaml)."""

GOLDEN_INVARIANTS = [
    {"id": "I1_layout_bhtd", "assert": "per-layer K and V are [B, H, T, D]", "tolerance": None},
    {
        "id": "I2_role_axis",
        "assert": "joint axis 1 index 0 is K and index 1 is V",
        "tolerance": None,
    },
    {"id": "I3_dtype_bf16", "assert": "cache tensors stored as bfloat16", "tolerance": None},
    {"id": "I4_finite", "assert": "all K/V entries finite", "tolerance": None},
    {
        "id": "I5_rope_flag",
        "assert": "rope_applied True iff keys still carry rotation",
        "tolerance": None,
    },
    {
        "id": "I6_grid_alignment",
        "assert": "T matches TokenGrid; specials sentinel",
        "tolerance": None,
    },
    {"id": "I7_checksum", "assert": "sha256 of serialized kv matches manifest", "tolerance": None},
]
