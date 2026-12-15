"""Tests for Person 2 Evaluation (ISSUE-045), Gate 1 (ISSUE-049), and Gate 2 (ISSUE-050)."""

import json
from pathlib import Path

import pytest

from configs.profiles import BENCHMARK_MODEL_HEAVY, BENCHMARK_MODEL_LIGHT
from src.codegen.ingestion import ingest_ui_tree
from src.codegen.rag.embeddings import get_embedder
from src.evaluation._pipeline2_helper import evaluate_one_uir, has_babel_parser
from src.evaluation.gate1_embeddings import (
    apply_gate1_decision,
    benchmark_embedder,
    compute_retrieval_metrics,
    main as gate1_main,
    run_gate1,
)
from src.evaluation.gate2_model_routing import (
    build_gate2_arm_config,
    render_gate2_markdown,
    run_gate2_ablation,
)
from src.evaluation.person2_eval import run_person2_eval

UIR_SAMPLES_DIR = Path(__file__).parent / "fixtures" / "uir_samples"
RAG_QUERIES_PATH = Path(__file__).parent / "fixtures" / "rag_benchmark_queries.json"


def test_all_20_uir_samples_exist_and_validate_against_schema():
    files = sorted(UIR_SAMPLES_DIR.glob("*.json"))
    assert len(files) == 20
    for f in files:
        doc = ingest_ui_tree(str(f))
        assert doc["schema_version"] == "1.0.0"
        assert doc["root"]["id"] == "root"


def test_embedder_supports_optional_device_without_breaking_cpu_default(monkeypatch):
    emb_default = get_embedder("qwen3-0.6b")
    assert emb_default.device == "cpu"

    emb_cuda = get_embedder("qwen3-4b", device="cuda")
    assert emb_cuda.device == "cuda"

    monkeypatch.setenv("MIRROR_UI_EMBEDDER_DEVICE", "cuda:0")
    emb_env = get_embedder("qwen3-8b")
    assert emb_env.device == "cuda:0"


async def _fake_babel_validator(paths, cwd=None):
    errors = {}
    for rel in paths:
        src = (Path(cwd) / rel).read_text(encoding="utf-8")
        if "<<<" in src or "const =" in src:
            errors[rel] = [{"message": "Unexpected token", "line": 1, "col": 7, "recoverable": False}]
        else:
            errors[rel] = []
    return errors


def test_person2_eval_mock_llm_and_syntax_failure_handling(monkeypatch, tmp_path):
    # Happy path across 3 sample fixtures
    report = run_person2_eval(
        UIR_SAMPLES_DIR, mock_llm=True, validator=_fake_babel_validator, limit=3
    )
    assert report["sample_count"] == 3
    assert report["compilation_pass_rate"] == pytest.approx(1.0)
    assert report["mean_cwssim"] is None
    assert report["mean_clip_score"] is None
    assert len(report["sample_results"]) == 3

    # Edge case: broken JSX forces compilation failure without crashing
    async def _bad_chat(_messages):
        return "const = ;;; {{{ <<<"

    monkeypatch.setattr(
        "src.evaluation._pipeline2_helper.build_mock_chat_for_role",
        lambda: (lambda _role: _bad_chat),
    )
    res_fail = evaluate_one_uir(
        UIR_SAMPLES_DIR / "01_login_form.json",
        mock_llm=True,
        use_rag=False,
        use_loops=False,
        validator=_fake_babel_validator,
    )
    assert res_fail["compiled"] is False


def test_gate1_metrics_decision_rule_and_hash_smoke():
    queries = json.loads(RAG_QUERIES_PATH.read_text(encoding="utf-8"))
    assert len(queries) == 30

    metrics = compute_retrieval_metrics(
        [{"expected_ids": ["a"]}, {"expected_ids": ["b"]}],
        [["x", "a", "y"], ["z", "w", "q"]],
    )
    assert metrics["recall_at_3"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx(0.25)

    # Pending when 8B missing
    pending = apply_gate1_decision([{"embedder": "qwen3-0.6b", "recall_at_3": 0.90}])
    assert pending["status"] == "pending_remote_gpu_arms"

    # <= 3% gap keeps 0.6B
    keep_06 = apply_gate1_decision([
        {"embedder": "qwen3-0.6b", "recall_at_3": 0.88},
        {"embedder": "qwen3-8b", "recall_at_3": 0.91},
    ])
    assert keep_06["status"] == "decided"
    assert keep_06["selected_default"] == "qwen3-0.6b"

    # > 3% gap promotes 4B for benchmark
    promote_4b = apply_gate1_decision([
        {"embedder": "qwen3-0.6b", "recall_at_3": 0.80},
        {"embedder": "qwen3-8b", "recall_at_3": 0.90},
    ])
    assert promote_4b["status"] == "decided"
    assert "qwen3-4b" in promote_4b["selected_default"]

    # Smoke run with HashEmbedder across all 30 queries
    smoke = run_gate1(RAG_QUERIES_PATH, embedders=("hash",))
    assert smoke["query_count"] == 30
    assert len(smoke["arms"]) == 1
    assert smoke["arms"][0]["embedder"] == "hash"


def test_gate2_arm_configs_and_mock_ablation():
    arm_a = build_gate2_arm_config("A")
    assert arm_a["use_rag"] is False and arm_a["use_loops"] is False

    arm_b = build_gate2_arm_config("B")
    assert arm_b["profile"].name == "laptop"
    assert arm_b["use_rag"] is True and arm_b["use_loops"] is True

    arm_c = build_gate2_arm_config("C")
    assert arm_c["profile"].route("component_naming").model == BENCHMARK_MODEL_HEAVY
    assert arm_c["profile"].route("codegen_leaf").model == BENCHMARK_MODEL_HEAVY

    arm_d = build_gate2_arm_config("D")
    assert arm_d["profile"].name == "benchmark"
    assert arm_d["profile"].route("component_naming").model == BENCHMARK_MODEL_LIGHT
    assert arm_d["profile"].route("codegen_shell").model == BENCHMARK_MODEL_HEAVY

    ablation = run_gate2_ablation(
        UIR_SAMPLES_DIR,
        arms=("A", "B", "C", "D"),
        mock_llm=True,
        validator=_fake_babel_validator,
        limit=2,
    )
    assert len(ablation["arms"]) == 4
    assert all(a["compilation_pass_rate"] == pytest.approx(1.0) for a in ablation["arms"])


def test_person2_eval_live_babel_manifest_and_cwssim_aggregation(monkeypatch, tmp_path):
    assert has_babel_parser(), "tools/node_modules/@babel/parser should be installed"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps([{"id": "login", "uir": str(UIR_SAMPLES_DIR / "01_login_form.json"), "image": None}]),
        encoding="utf-8",
    )

    async def _fake_eval_one(uir_path, **kwargs):
        return {
            "sample": Path(uir_path).name,
            "compiled": True,
            "validation_status": "valid",
            "files_generated": 2,
            "generation_failures": 0,
            "ssim": 0.8,
            "cw_ssim": 0.92,
            "element_match": 0.85,
            "lpips": 0.75,
            "clip": 0.88,
            "dreamsim": 0.9,
            "composite": 0.86,
            "iterations": 1,
            "latency_s": 0.1,
            "render_error": None,
        }

    monkeypatch.setattr("src.evaluation.person2_eval.evaluate_one_uir_async", _fake_eval_one)
    report = run_person2_eval(manifest_path=manifest_path, mock_llm=True, use_rag=False)
    assert report["sample_count"] == 1
    assert report["mean_ssim"] == pytest.approx(0.8)
    assert report["mean_cwssim"] == pytest.approx(0.92)
    assert report["mean_lpips"] == pytest.approx(0.75)
    assert report["mean_dreamsim"] == pytest.approx(0.9)


def test_gate1_device_env_propagation_and_from_json_merge(monkeypatch, tmp_path):
    queries = json.loads(RAG_QUERIES_PATH.read_text(encoding="utf-8"))[:3]
    monkeypatch.setenv("MIRROR_UI_EMBEDDER_DEVICE", "cuda:1")

    seen_devices = []

    class _StubEmbedder:
        name = "qwen3-0.6b"

        def __init__(self, dev):
            self.device = dev

        def embed_documents(self, texts):
            return [[float((i + 1) % 7) for i in range(8)] for _ in texts]

        def embed_query(self, text):
            return [1.0] * 8

    def _fake_get_embedder(spec, device=None):
        seen_devices.append((spec, device))
        return _StubEmbedder(device)

    monkeypatch.setattr("src.evaluation.gate1_embeddings.get_embedder", _fake_get_embedder)
    arm_res = benchmark_embedder("qwen3-0.6b", queries)
    assert seen_devices == [("qwen3-0.6b", "cuda:1")]
    assert arm_res["device"] == "cuda:1"

    cpu_json = tmp_path / "cpu.json"
    gpu_json = tmp_path / "gpu.json"
    out_json = tmp_path / "merged.json"
    md_out = tmp_path / "gate1.md"

    cpu_json.write_text(
        json.dumps({"arms": [{"embedder": "qwen3-0.6b", "device": "cpu", "query_count": 30, "recall_at_3": 0.9, "mrr": 0.85, "mean_latency_ms": 12.0, "peak_rss_mb": 200.0, "peak_vram_mb": 0.0}]}),
        encoding="utf-8",
    )
    gpu_json.write_text(
        json.dumps({"arms": [{"embedder": "qwen3-8b", "device": "cuda", "query_count": 30, "recall_at_3": 0.92, "mrr": 0.88, "mean_latency_ms": 20.0, "peak_rss_mb": 400.0, "peak_vram_mb": 16000.0}]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "sys.argv",
        ["gate1_embeddings", "--from-json", str(cpu_json), str(gpu_json), "--out", str(out_json), "--md-out", str(md_out)],
    )
    gate1_main()
    merged = json.loads(out_json.read_text(encoding="utf-8"))
    assert [a["embedder"] for a in merged["arms"]] == ["qwen3-0.6b", "qwen3-8b"]
    assert merged["decision"]["status"] == "decided"
    assert merged["decision"]["selected_default"] == "qwen3-0.6b"
    assert md_out.exists()


def test_gate2_manifest_cwssim_deep_metrics_and_markdown(monkeypatch, tmp_path):
    manifest_path = tmp_path / "gate2_manifest.json"
    manifest_path.write_text(
        json.dumps([{"id": "login", "uir": str(UIR_SAMPLES_DIR / "01_login_form.json"), "image": None}]),
        encoding="utf-8",
    )
    sentinel_deep = object()
    seen_deep = []

    async def _fake_eval_one(uir_path, **kwargs):
        seen_deep.append(kwargs.get("deep_metrics"))
        return {
            "sample": Path(uir_path).name,
            "compiled": True,
            "validation_status": "valid",
            "files_generated": 2,
            "generation_failures": 0,
            "ssim": 0.78,
            "cw_ssim": 0.89,
            "element_match": 0.82,
            "lpips": 0.71,
            "clip": 0.84,
            "dreamsim": 0.88,
            "composite": 0.83,
            "iterations": 1,
            "latency_s": 0.12,
            "render_error": None,
        }

    monkeypatch.setattr("src.evaluation.gate2_model_routing.evaluate_one_uir_async", _fake_eval_one)
    monkeypatch.setattr("src.evaluation.gate2_model_routing.build_deep_metrics", lambda device=None: sentinel_deep)

    report = run_gate2_ablation(
        manifest_path=manifest_path,
        arms=("A", "D"),
        mock_llm=True,
        enable_deep_metrics=True,
    )
    assert seen_deep == [sentinel_deep, sentinel_deep]
    assert report["arms"][0]["mean_cwssim"] == pytest.approx(0.89)
    assert report["arms"][0]["mean_dreamsim"] == pytest.approx(0.88)

    md = render_gate2_markdown(report)
    assert "Mean CW-SSIM" in md
    assert "0.8900" in md
    assert "configs/profiles.py" in md


def test_pipeline2_helper_passes_valid_render_page_kwargs(monkeypatch, tmp_path):
    import inspect
    from PIL import Image
    from src.codegen.browser_render import RenderOutcome, STATUS_RENDERED, STAGE_DONE, render_page as real_render_page

    valid_params = set(inspect.signature(real_render_page).parameters)
    captured_calls = []
    shot_path = tmp_path / "shot.png"
    Image.new("RGB", (1280, 800), color="white").save(shot_path)

    async def _spy_render_page(files, **kwargs):
        captured_calls.append(set(kwargs))
        assert set(kwargs).issubset(valid_params), f"Invalid render_page kwargs: {set(kwargs) - valid_params}"
        assert "screenshot_path" in kwargs
        return RenderOutcome(
            status=STATUS_RENDERED,
            stage=STAGE_DONE,
            screenshot=shot_path,
            width=1280,
            height=800,
            viewport=(1280, 800),
            boxes={"root": {"x": 0, "y": 0, "w": 1280, "h": 800}},
        )

    monkeypatch.setattr("src.evaluation._pipeline2_helper.render_page", _spy_render_page)
    res = evaluate_one_uir(
        UIR_SAMPLES_DIR / "01_login_form.json",
        mock_llm=True,
        use_rag=False,
        render=True,
        validator=_fake_babel_validator,
        work_dir=tmp_path / "work",
    )
    assert len(captured_calls) == 1
    assert res["render_error"] is None
    assert res["element_match"] is not None


def test_missing_app_entrypoint_counts_as_compilation_failure(monkeypatch, tmp_path):
    async def _empty_chat(_messages):
        raise TimeoutError("simulated LLM timeout")

    monkeypatch.setattr(
        "src.evaluation._pipeline2_helper.build_mock_chat_for_role",
        lambda: (lambda _role: _empty_chat),
    )
    single_dir = tmp_path / "uirs"
    single_dir.mkdir()
    (single_dir / "01_login_form.json").write_text(
        (UIR_SAMPLES_DIR / "01_login_form.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    report = run_person2_eval(
        single_dir,
        mock_llm=True,
        use_rag=False,
        validator=_fake_babel_validator,
    )
    assert report["sample_count"] == 1
    assert report["compilation_pass_rate"] == pytest.approx(0.0)
    assert report["sample_results"][0]["compiled"] is False
    assert report["sample_results"][0]["validation_status"] == "missing_entrypoint"
    assert report["sample_results"][0]["generation_failures"] >= 1
    assert isinstance(report["sample_results"][0]["generation_errors"], dict)
    assert len(report["sample_results"][0]["generation_errors"]) == report["sample_results"][0]["generation_failures"]
