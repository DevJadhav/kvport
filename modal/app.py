"""Modal app. Every GPU/CPU entrypoint calls validate_manifest first."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kvport.env_report import collect_env
from kvport.envfile import load_envfile
from kvport.modal_pins import PINNED
from kvport.provenance import default_manifest, validate_manifest

load_envfile()

_REPO = Path(__file__).resolve().parents[1]


HF_SECRET_NAME = "huggingface-secret"  # workspace secret holding HF_TOKEN


def _hf_modal_secrets(modal_mod: Any) -> list[Any]:
    token = __import__("os").environ.get("HF_TOKEN") or __import__("os").environ.get(
        "HUGGING_FACE_HUB_TOKEN"
    )
    if not token:  # no local token: use the workspace secret, nothing leaves this machine
        return [modal_mod.Secret.from_name(HF_SECRET_NAME)]
    return [modal_mod.Secret.from_dict({"HF_TOKEN": token, "HUGGING_FACE_HUB_TOKEN": token})]


def _require_manifest() -> dict[str, Any]:
    manifest = default_manifest(image_digest=PINNED.get("torch", "local"))
    validate_manifest(manifest)
    return manifest


def _persist_ridge_checks(out: dict[str, Any]) -> None:
    from kvport.cloud.ridge_checks import persist_ridge_checks
    from kvport.config import ROOT
    from kvport.mappers.layer_select import save_r2_heatmap

    persist_ridge_checks(ROOT, out)
    reports = ROOT / "artifacts/reports"
    reports.mkdir(parents=True, exist_ok=True)
    same = out.get("same_model") or {}
    for name, row in same.items():
        if not isinstance(row, dict):
            continue
        for role, key in (("k", "layer_r2_k"), ("v", "layer_r2_v")):
            mat = row.get(key)
            if mat:
                import numpy as np

                save_r2_heatmap(
                    reports / f"r2_heatmap_{name}_{role}.csv",
                    np.asarray(mat, dtype=float),
                )


def _persist_json(cmd: str, out: dict[str, Any]) -> None:
    from kvport.cloud.ridge_checks import _jsonable
    from kvport.config import ROOT

    dest = ROOT / f"artifacts/manifests/{cmd.replace('-', '_')}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    import json

    slim = {k: v for k, v in _jsonable(out).items() if k not in {"r2_K", "r2_V"}}
    dest.write_text(json.dumps(slim, indent=2, sort_keys=True, default=str) + "\n")


def _persist_oracle(out: dict[str, Any]) -> None:
    from kvport.config import ROOT
    from kvport.rope.roundtrip import write_rope_roundtrip

    report = out.get("oracle_report")
    if report:
        path = ROOT / "artifacts/reports/injection_oracle.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(report))
    rope = out.get("rope") or {}
    if rope:
        write_rope_roundtrip(ROOT / "artifacts/manifests/rope_roundtrip.json", rope)
    summary = out.get("summary")
    if summary:
        import json

        (ROOT / "artifacts/manifests/injection_oracle.json").write_text(
            json.dumps(
                {
                    "n": out.get("n"),
                    "passed": out.get("passed"),
                    "summary": summary,
                    "skipped": out.get("skipped"),
                    "extras": out.get("extras"),
                    "rope": out.get("rope"),
                },
                indent=2,
                default=str,
            )
            + "\n"
        )


def ping() -> dict[str, Any]:
    validate_manifest(default_manifest())
    env = collect_env(image_digest=None)
    env["pins"] = dict(PINNED)
    return env


try:
    import modal

    app = modal.App("kvport")
    _base = modal.Image.debian_slim(python_version=PINNED["python"]).pip_install(
        f"torch=={PINNED['torch']}",
        f"transformers=={PINNED['transformers']}",
        "accelerate>=1.0",
        "safetensors>=0.5",
        "pydantic>=2.8",
        "pyyaml>=6.0",
        "numpy>=2.0",
        "scipy>=1.13",
        "scikit-learn>=1.5",
        "tokenizers>=0.21",
        "datasets>=3.0",
        "pyarrow>=17.0",
        "jsonschema>=4.23",
    )

    def _attach_repo(img: Any) -> Any:
        """Env + local dirs; must come after every pip_install."""
        img = img.env(
            {
                "HF_HOME": "/vol/weights/hf",
                "PYTHONPATH": "/opt/kvport/src",
                "KVPORT_ROOT": "/opt/kvport",
            }
        )
        img = (
            img.add_local_dir(str(_REPO / "src"), remote_path="/opt/kvport/src")
            .add_local_dir(str(_REPO / "configs"), remote_path="/opt/kvport/configs")
            .add_local_dir(str(_REPO / "specs"), remote_path="/opt/kvport/specs")
            .add_local_dir(
                str(_REPO / "artifacts/manifests"), remote_path="/opt/kvport/artifacts/manifests"
            )
            .add_local_dir(str(_REPO / "tests/golden"), remote_path="/opt/kvport/tests/golden")
        )
        _reports = _REPO / "artifacts/reports"
        if _reports.is_dir():
            img = img.add_local_dir(str(_reports), remote_path="/opt/kvport/artifacts/reports")
        return img

    image = _attach_repo(_base)
    lm_eval_image = _attach_repo(_base.pip_install("lm-eval>=0.4.5"))

    @app.function(image=image, timeout=300)
    def modal_ping() -> dict[str, Any]:
        validate_manifest(default_manifest())
        import torch

        env = ping()
        env["image_digest"] = str(PINNED["torch"])
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        return env

    @app.function(image=image, gpu="A100-80GB", timeout=600)
    def gpu_determinism() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        import torch

        from kvport.determinism import set_determinism

        set_determinism(0)
        a = torch.randn(64, 64, device="cuda")
        left = a @ a.T
        set_determinism(0)
        b = torch.randn(64, 64, device="cuda")
        right = b @ b.T
        return {
            "ok": bool(torch.allclose(left, right, atol=1e-6)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": (
                torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
            ),
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_count": int(torch.cuda.device_count()),
            "cuda_available": True,
        }

    @app.local_entrypoint()
    def main(cmd: str = "ping", n_prompts: int = 2) -> None:
        if cmd == "determinism":
            print(gpu_determinism.remote())
        elif cmd == "injection-oracle":
            out = injection_oracle.remote(n_prompts=n_prompts)
            _persist_oracle(out)
            print(out)
        elif cmd == "native-identity-floor":
            out = native_identity_floor.remote(n_prompts=n_prompts)
            _persist_json("native_identity_floor", out)
            print(out)
        elif cmd == "backend-parity":
            out = backend_parity.remote()
            _persist_json("backend_parity", out)
            print(out)
        elif cmd == "ridge-checks":
            out = ridge_checks.remote()
            _persist_ridge_checks(out)
            print(out)
        elif cmd == "within-family-standalone":
            n = 3
            parts = list(within_family_standalone_shard.starmap([(i, n) for i in range(n)]))
            out = within_family_standalone_finalize.remote(parts)
            _persist_json(cmd, out)
            print(out)
        elif cmd == "within-family-transfer":
            parts = list(within_family_transfer_k.starmap([("12",), ("1",), ("all",)]))
            out = within_family_transfer_finalize.remote(parts)
            _persist_json(cmd, out)
            print(out)
        elif cmd == "within-family-fit":
            import signal

            def _ignore_sig(signum: int, frame: object) -> None:
                return

            for _sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
                try:
                    signal.signal(_sig, _ignore_sig)
                except (ValueError, OSError):
                    pass
            fc = within_family_fit.spawn()
            call_id = getattr(fc, "object_id", None) or str(fc)
            print(f"fit spawned FunctionCall {call_id}", flush=True)
            from kvport.config import ROOT

            call_path = ROOT / "artifacts/manifests/within_family_fit_call.txt"
            call_path.parent.mkdir(parents=True, exist_ok=True)
            call_path.write_text(str(call_id) + "\n")
            out = fc.get()
            _persist_json(cmd, out)
            print(out)
        elif cmd in _WITHIN_FAMILY_CMDS:
            out = _WITHIN_FAMILY_CMDS[cmd].remote()
            _persist_json(cmd, out)
            print(out)
        else:
            print(modal_ping.remote())

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes={"/vol/weights": modal.Volume.from_name("kvport-weights")},
    )
    def injection_oracle(n_prompts: int = 1000) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.injection_oracle import run_injection_oracle

        return run_injection_oracle(n_prompts=n_prompts)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=7_200,
        secrets=_hf_modal_secrets(modal),
        volumes={"/vol/weights": modal.Volume.from_name("kvport-weights")},
    )
    def native_identity_floor(n_prompts: int = 200) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.injection_oracle import run_native_identity_floor

        return run_native_identity_floor(n_prompts=n_prompts)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=7_200,
        secrets=_hf_modal_secrets(modal),
        volumes={"/vol/weights": modal.Volume.from_name("kvport-weights")},
    )
    def backend_parity() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.injection_oracle import run_backend_parity

        return run_backend_parity()

    @app.function(
        image=lm_eval_image,
        gpu="A100-80GB",
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes={"/vol/weights": modal.Volume.from_name("kvport-weights")},
    )
    def ridge_checks() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.ridge_checks import run_ridge_checks

        return run_ridge_checks()

    _vol_features = modal.Volume.from_name("kvport-features", create_if_missing=True)
    _volumes = {
        "/vol/weights": modal.Volume.from_name("kvport-weights"),
        "/vol/features": _vol_features,
    }

    def _commit_features() -> None:
        _vol_features.commit()

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_capture_8b() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import SRC, run_within_family_capture

        out = run_within_family_capture(SRC)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB:2",
        timeout=14_400,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_capture_32b() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import TGT, run_within_family_capture

        out = run_within_family_capture(TGT)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=28_800,
        memory=262_144,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_fit() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_fit

        out = run_within_family_fit()
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB:2",
        timeout=21_600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_standalone_shard(shard_i: int, n_shards: int = 3) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_standalone_shard

        return run_within_family_standalone_shard(shard_i, n_shards)

    @app.function(
        image=image,
        timeout=600,
        volumes=_volumes,
    )
    def within_family_standalone_finalize(parts: list[dict[str, Any]]) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_standalone_finalize

        out = run_within_family_standalone_finalize(parts)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB:2",
        timeout=21_600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_standalone() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_standalone

        out = run_within_family_standalone()
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB:2",
        timeout=21_600,
        memory=131_072,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_transfer_k(key: str) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_transfer_k

        return run_within_family_transfer_k(key)

    @app.function(
        image=image,
        timeout=600,
        volumes=_volumes,
    )
    def within_family_transfer_finalize(parts: list[dict[str, Any]]) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_transfer_finalize

        out = run_within_family_transfer_finalize(parts)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB:2",
        timeout=21_600,
        memory=131_072,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_transfer() -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_transfer

        out = run_within_family_transfer()
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB:2",
        timeout=7_200,
        memory=131_072,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def within_family_scoring_probe(n_chunks: int = 4) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.within_family import run_within_family_scoring_probe

        out = run_within_family_scoring_probe(n_chunks=n_chunks)
        _commit_features()
        return out

    _WITHIN_FAMILY_CMDS = {
        "within-family-capture-8b": within_family_capture_8b,
        "within-family-capture-32b": within_family_capture_32b,
        "within-family-fit": within_family_fit,
        "within-family-standalone": within_family_standalone,
        "within-family-transfer": within_family_transfer,
    }

    @app.function(
        image=image,
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def capture_prepare() -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.capture import run_capture_prepare

        out = run_capture_prepare()
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=21_600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        scaledown_window=2,
    )
    def capture_shard(shard_i: int, n_shards: int = 10) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.capture import run_capture_shard

        out = run_capture_shard(shard_i, n_shards)
        _commit_features()
        return out

    @app.function(
        image=image,
        timeout=3_600,
        volumes=_volumes,
    )
    def capture_finalize() -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.capture import run_capture_finalize

        out = run_capture_finalize()
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=14_400,
        volumes=_volumes,
        scaledown_window=2,
    )
    def cross_family_gather_shard(shard_i: int, n_shards: int = 10) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.cross_family import run_cross_family_gather_shard

        out = run_cross_family_gather_shard(shard_i, n_shards)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=21_600,
        memory=131_072,
        retries=0,
        volumes=_volumes,
        scaledown_window=2,
    )
    def cross_family_fit_shard(shard_i: int, n_shards: int = 10) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.cross_family import run_cross_family_fit_shard

        out = run_cross_family_fit_shard(shard_i, n_shards)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=3600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def cross_family_r2_diagnostics(direction: str, transport: str) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.cross_family import compute_r2_diagnostics_for_pair

        out = compute_r2_diagnostics_for_pair(direction, transport)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=21_600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def cross_family_eval_shard(
        shard_i: int, n_shards: int = 10, experiment: str = ""
    ) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.cross_family import run_cross_family_eval_shard

        print(
            f"modal cross_family_eval_shard shard={shard_i}/{n_shards} experiment={experiment!r}",
            flush=True,
        )
        return run_cross_family_eval_shard(shard_i, n_shards, experiment)

    @app.function(
        image=image,
        timeout=1_800,
        volumes=_volumes,
    )
    def cross_family_finalize(parts: list[dict[str, Any]], experiment: str = "") -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.cross_family import run_cross_family_finalize

        print(
            f"modal cross_family_finalize experiment={experiment!r} n_parts={len(parts)}",
            flush=True,
        )
        return run_cross_family_finalize(parts, experiment)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=21_600,
        memory=131_072,
        retries=0,
        volumes=_volumes,
        scaledown_window=2,
    )
    def residual_mlp_shard(
        shard_i: int,
        n_shards: int = 8,
        experiment: str = "",
        smoke: bool = False,
    ) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.residual_mlp import run_residual_mlp_shard

        print(
            f"modal residual_mlp_shard shard={shard_i}/{n_shards} "
            f"experiment={experiment!r} smoke={smoke}",
            flush=True,
        )
        out = run_residual_mlp_shard(shard_i, n_shards, experiment, smoke)
        _commit_features()
        return out

    @app.function(
        image=image,
        timeout=1_800,
        volumes=_volumes,
    )
    def residual_mlp_finalize(parts: list[dict[str, Any]], experiment: str = "") -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.residual_mlp import run_residual_mlp_finalize

        print(
            f"modal residual_mlp_finalize experiment={experiment!r} n_parts={len(parts)}",
            flush=True,
        )
        out = run_residual_mlp_finalize(parts, experiment)
        _commit_features()
        return out

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=21_600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def frozen_eval_shard(shard_i: int, n_shards: int = 8) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.frozen_eval import run_frozen_eval_shard

        return run_frozen_eval_shard(shard_i, n_shards)

    @app.function(
        image=image,
        timeout=1_800,
        volumes=_volumes,
    )
    def frozen_eval_finalize(parts: list[dict[str, Any]]) -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.frozen_eval import run_frozen_eval_finalize

        return run_frozen_eval_finalize(parts)

    @app.function(
        image=image,
        gpu="H100",
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def systems_shard(shard_i: int, n_shards: int = 2) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="H100"))
        from kvport.cloud.systems import run_systems_shard

        return run_systems_shard(shard_i, n_shards)

    @app.function(
        image=image,
        timeout=1_800,
        volumes=_volumes,
    )
    def systems_finalize(parts: list[dict[str, Any]]) -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.systems import run_systems_finalize

        return run_systems_finalize(parts)

    @app.function(
        image=image,
        timeout=1_800,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
    )
    def handoff_prepare() -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.handoff_eval import run_handoff_prepare

        return run_handoff_prepare()

    # Cost guards for the handoff stages: no retries (a failed shard must not respawn), at most one
    # container per direction, and a timeout the budget ledger charges as the worst case.
    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=9_000,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=49_152,
        scaledown_window=2,
        retries=0,
        max_containers=2,
    )
    def handoff_eval_shard(
        shard_i: int,
        n_shards: int = 2,
        dataset: str = "fineweb_dev",
        n_docs: int = 100,
        n_gen: int = 256,
        run_tag: str = "full",
        free_run: bool = True,
        deadline_s: float = 8_100.0,
    ) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.handoff_eval import run_handoff_eval_shard

        return run_handoff_eval_shard(
            shard_i, n_shards, dataset, n_docs, n_gen, run_tag, free_run, deadline_s
        )

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=3_600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=49_152,
        scaledown_window=2,
        retries=0,
        max_containers=2,
    )
    def handoff_hellaswag_shard(
        shard_i: int,
        n_shards: int = 2,
        n_items: int = 1000,
        run_tag: str = "full",
        deadline_s: float = 2_400.0,
    ) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.handoff_eval import run_handoff_hellaswag_shard

        return run_handoff_hellaswag_shard(shard_i, n_shards, n_items, run_tag, deadline_s)

    @app.function(
        image=image,
        gpu="H100",
        timeout=5_400,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=49_152,
        scaledown_window=2,
        retries=0,
        max_containers=2,
    )
    def handoff_latency_shard(shard_i: int, n_shards: int = 2, n_docs: int = 12) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="H100"))
        from kvport.cloud.handoff_eval import run_handoff_latency_shard

        return run_handoff_latency_shard(shard_i, n_shards, n_docs)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def layer_diag_shard(shard_i: int, n_shards: int = 2) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.diagnostics import run_layer_diag_shard

        return run_layer_diag_shard(shard_i, n_shards)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def rope_position_diag_shard(n_docs: int = 30) -> dict[str, Any]:
        """RoPE theta-mismatch check: suffix-NLL recovery vs transplanted-cache
        length, both gated directions, frozen bundles (no refit, no new capture)."""
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.diagnostics import run_rope_position_diag_shard

        return run_rope_position_diag_shard(n_docs)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=10_800,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def rope_native_anchor_diag_shard(n_docs: int = 30) -> dict[str, Any]:
        """Native-anchor ablation: isolates "large transplanted position" from
        "zero native context before the scored window" at the prefix lengths
        rope_position_diag_shard shows have already collapsed. Frozen bundles,
        no refit, no new capture."""
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.diagnostics import run_rope_native_anchor_diag_shard

        return run_rope_native_anchor_diag_shard(n_docs)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=21_600,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def qk_norm_ablation_shard(
        fit_docs: int = 100,
        sel_docs: int = 40,
        dev_docs: int = 40,
        rec_docs: int = 20,
        k: int = 12,
    ) -> dict[str, Any]:
        """Qwen->Llama QK-norm ablation: pre-norm vs post-norm K ridge mapper, each
        with its own independently re-derived top-k source-layer selection,
        R^2 + suffix-NLL recovery + k_norm gamma uniformity."""
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.diagnostics import run_qk_norm_ablation_shard

        return run_qk_norm_ablation_shard(fit_docs, sel_docs, dev_docs, rec_docs, k)

    @app.function(
        image=image,
        gpu="A100-80GB",
        timeout=7_200,
        secrets=_hf_modal_secrets(modal),
        volumes=_volumes,
        memory=131_072,
        scaledown_window=2,
    )
    def layer_bands_shard(shard_i: int, n_shards: int = 4) -> dict[str, Any]:
        validate_manifest(default_manifest(gpu_type="A100-80GB"))
        from kvport.cloud.layer_bands import run_layer_bands_shard

        return run_layer_bands_shard(shard_i, n_shards)

    @app.function(
        image=image,
        timeout=1_800,
        volumes=_volumes,
    )
    def layer_bands_finalize(parts: list[dict[str, Any]]) -> dict[str, Any]:
        validate_manifest(default_manifest())
        from kvport.cloud.layer_bands import run_layer_bands_finalize

        return run_layer_bands_finalize(parts)

except ImportError:
    app = None
    image = None
    lm_eval_image = None
    modal_ping = None  # type: ignore[assignment]
    injection_oracle = None  # type: ignore[assignment]
    ridge_checks = None  # type: ignore[assignment]
