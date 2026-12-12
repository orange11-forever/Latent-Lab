"""Offline regressions for controlled training and effective probe conditions."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from latentlab import probe, trainer
from latentlab.checkpoints import training_corpus
from latentlab.compare import compare_runs
from latentlab.store import read_event_file, read_json, summarize, write_json


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _run(directory: Path, spec: dict, worker=trainer._run_subprocess) -> dict:
    spec = {**spec, "id": directory.name}
    (directory / "artifacts").mkdir(parents=True)
    write_json(directory / "spec.json", spec)
    assert worker(directory) == 0, read_json(directory / "status.json")
    events, _ = read_event_file(directory / "events.jsonl")
    return {"spec": spec, "events": events, "summary": summarize(spec, events)}


def _tiny(**overrides):
    spec, _ = trainer.build_training_spec({
        "dataset_id": "math_seq", "device": "cpu", "steps": 1, "batch_size": 4,
        "n_layer": 1, "n_head": 1, "d_model": 16, "block_size": 16, "lr": .003,
        **overrides,
    })
    return spec


@pytest.mark.parametrize("dataset", ["classical_cn", "math_seq"])
def test_repeated_text_is_split_by_original_work_before_replication(tmp_path, dataset):
    spec = _tiny(dataset_id=dataset)
    corpus = training_corpus(tmp_path, spec)
    split = spec["input"].get("train_chars", len(corpus["text"]) * 9 // 10)
    train, val = corpus["text"][:split], corpus["text"][split:]
    assert set(train.splitlines()).isdisjoint(val.splitlines())
    assert len(val) > 128
    assert spec["input"]["data_split"] == "grouped_v1"
    if dataset == "classical_cn":
        assert ("壬戌之秋" in train) == ("客亦知夫水与月乎" in train)
        assert all(line not in train for line in val.splitlines() if line)


def test_changing_training_batch_size_or_seed_cannot_resample_validation(tmp_path):
    a = _run(tmp_path / "run-1", _tiny(batch_size=4, val_samples=53))
    b = _run(tmp_path / "run-2", _tiny(batch_size=32, val_samples=53))
    vals = [[e["val_loss"] for e in run["events"] if e["type"] == "val"] for run in (a, b)]
    assert vals[0][0] == vals[1][0]
    frozen = a["spec"]["capture"]["validation"]
    assert frozen == b["spec"]["capture"]["validation"]
    assert frozen == _tiny(seed=44, val_samples=53)["capture"]["validation"]
    assert frozen != _tiny(val_seed=18, val_samples=53)["capture"]["validation"]
    assert len(set(frozen["indices"])) == a["summary"]["val_samples"] == 53
    assert compare_runs([a, b])["changed_keys"] == ["config.batch_size"]


def test_validation_does_not_silently_substitute_a_modified_sample(tmp_path):
    spec = _tiny()
    plan = spec["capture"].get("validation")
    assert plan and plan["indices"]
    plan["indices"][0] += 1
    (tmp_path / "artifacts").mkdir()
    write_json(tmp_path / "spec.json", {**spec, "id": "run-1"})
    assert trainer._run_subprocess(tmp_path) == 1
    assert "验证" in read_json(tmp_path / "status.json")["error"]


def test_sparse_history_rebuilds_true_extrema_and_validation_scope(tmp_path):
    full = _run(tmp_path / "run-1", _tiny(steps=40, log_every=1, val_every=10))
    sparse = _run(tmp_path / "run-2", _tiny(steps=40, log_every=10, val_every=40))
    stats = sparse["summary"]
    steps = [e for e in full["events"] if e["type"] == "step"]
    peak = max(steps, key=lambda e: e["grad_norm"])
    minimum = min(steps, key=lambda e: e["loss"])
    assert stats["max_grad_norm"] == peak["grad_norm"]
    assert stats["max_grad_norm_step"] == peak["step"]
    assert stats["min_loss"] == minimum["loss"] and stats["min_loss_step"] == minimum["step"]
    assert stats["extrema_scope"] == "all_steps"
    assert stats["val_count"] == 2 and stats["val_every"] == 40
    assert len([e for e in sparse["events"] if e["type"] == "step"]) == 5
    assert "capture.val_every" in compare_runs([full, sparse])["changed_keys"]
    assert read_json(tmp_path / "run-2/status.json")["extrema"]["max_grad_norm_step"] == peak["step"]
    weights = [torch.load(tmp_path / rid / "artifacts/snap_final.pt", weights_only=True)["state_dict"]
               for rid in ("run-1", "run-2")]
    assert all(torch.equal(t, weights[1][name]) for name, t in weights[0].items())


def test_legacy_sampled_gradient_keeps_scope_and_missing_validation():
    history = [
        {"type": "start", "total_steps": 10}, {"type": "step", "step": 1, "grad_norm": 0.125, "loss": 2.},
        {"type": "lr", "step": 2, "lr": .03},
    ]
    stats = summarize({"source": "pytorch", "kind": "training"}, history)
    assert stats["min_val_loss"] is None and stats["last_val_loss"] is None
    assert stats.get("extrema_scope") == "recorded_points"
    assert stats["max_grad_norm_step"] == 1 and stats["last_step"] == 2


def test_old_run_preserves_corpus_validation_and_sampler_on_clone(tmp_path):
    from latentlab.experiments import training_request

    legacy = _tiny(dataset_id="classical_cn", data_split="legacy_v1", validation_mode="legacy_v1")
    legacy["id"] = "run-1"
    for key in ("batch_sampler", "val_seed", "val_samples", "validation_mode", "lr_schedule"):
        legacy["config"].pop(key, None)
    for key in ("data_split", "train_chars"):
        legacy["input"].pop(key, None)
    legacy["capture"].pop("validation", None)
    assert training_corpus(tmp_path, legacy)["sha256"] == "28856b14c52438a8de7926de37340ccc47882a73d699e4a00c03ef30005897a0"
    candidate, _ = trainer.build_training_spec({**training_request(legacy), "lr": .02})
    assert candidate["config"]["batch_sampler"] == "legacy_v02"
    assert candidate["config"]["validation_mode"] == "legacy_v1"
    a = _run(tmp_path / "run-1", legacy)
    b = _run(tmp_path / "run-2", candidate)
    assert compare_runs([a, b])["changed_keys"] == ["config.lr"]
    first, second = (next(e["val_loss"] for e in r["events"] if e["type"] == "val") for r in (a, b))
    assert first == second


def test_hf_generation_must_leave_one_prompt_token(tmp_path):
    with pytest.raises(ValueError, match="max_seq_len"):
        probe.build_probe_spec({"model_source": "hf_hub", "model_ref": "tiny/test", "prompt": "q",
                                "max_new_tokens": 24, "max_seq_len": 16}, tmp_path)


def test_local_fingerprint_covers_equal_size_weight_contents(tmp_path):
    from safetensors.torch import save_file
    from latentlab.experiments import probe_request

    write_json(tmp_path / "config.json", {"model_type": "qwen2"})
    path = tmp_path / "model.safetensors"
    save_file({"w": torch.zeros(4)}, path)
    before = probe.validate_local_model_dir(str(tmp_path))
    frozen = probe.build_probe_spec({"model_source": "local_dir", "model_ref": str(tmp_path),
                                     "prompt": "a", "device": "cpu"}, tmp_path)
    size = path.stat().st_size
    save_file({"w": torch.ones(4)}, path)
    assert path.stat().st_size == size
    after = probe.validate_local_model_dir(str(tmp_path))
    assert before["fingerprint"] != after["fingerprint"]
    folder = tmp_path / "run-1"
    folder.mkdir()
    write_json(folder / "spec.json", {**frozen, "id": folder.name})
    assert probe._run_subprocess(folder) == 1
    assert "指纹" in read_json(folder / "status.json")["error"]
    with pytest.raises(ValueError, match="指纹"):
        probe.build_probe_spec(probe_request(frozen), tmp_path)


def _save_tiny_qwen(tiny):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    backend = Tokenizer(WordLevel({"<unk>": 0, "a": 1, "b": 2}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>").save_pretrained(tiny)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=8, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=12, eos_token_id=7, pad_token_id=0,
    ))
    model.save_pretrained(tiny)


def test_offline_hf_probe_obeys_model_context_and_records_template_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    tiny = tmp_path / "tiny"
    _save_tiny_qwen(tiny)
    request = {"model_source": "local_dir", "model_ref": str(tiny), "device": "cpu", "dtype": "float16",
               "prompt": "a b " * 14, "apply_chat_template": True, "max_new_tokens": 2, "max_seq_len": 16}
    run = _run(tmp_path / "run-1", probe.build_probe_spec(request, tmp_path), probe._run_subprocess)
    assert run["summary"]["total_tokens"] <= 12
    resolved = run["summary"]["resolved"]
    assert resolved["prompt_tokens"] == 10 and resolved["original_prompt_tokens"] == 28
    assert resolved["max_seq_len"] == 12 and resolved["max_new_tokens"] == 2
    assert resolved["truncated"] and not resolved["apply_chat_template"]
    assert resolved["chat_template_available"] is False
    assert resolved["dtype"] == "float32" and resolved["device"] == "cpu"
    assert resolved["fingerprint"] == run["spec"]["model"]["sha256"]
    estimate = next(e for e in run["events"] if e["type"] == "capture_estimate")
    assert estimate["tensor_bytes"] >= run["summary"]["tensor_bytes"]
    assert estimate["device_bytes"] >= 2 * 12 * 12 * 4


def test_offline_hub_ref_pins_commit_and_survives_branch_change(tmp_path, monkeypatch):
    from latentlab.experiments import probe_request

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    commit = "ab" * 20
    repo = tmp_path / "models--latent-test--tiny"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text(commit, encoding="ascii")
    _save_tiny_qwen(repo / "snapshots" / commit)
    req = {"model_source": "hf_hub", "model_ref": "latent-test/tiny", "hf_endpoint": "https://huggingface.co",
           "cache_dir": str(tmp_path), "device": "cpu", "prompt": "a b", "max_new_tokens": 1}
    spec = probe.build_probe_spec(req, tmp_path)
    run = _run(tmp_path / "run-1", spec, probe._run_subprocess)
    resolved = run["summary"]["resolved"]
    assert spec["model"]["revision"] == "main"
    assert resolved["commit_hash"] == resolved["fingerprint"] == commit
    (repo / "refs/main").write_text("cd" * 20, encoding="ascii")
    frozen = probe.build_probe_spec(probe_request(spec, resolved), tmp_path)
    second = _run(tmp_path / "run-2", frozen, probe._run_subprocess)
    assert compare_runs([run, second])["control_status"] == "identical"


@pytest.fixture(scope="module")
def probes(tmp_path_factory):
    root = tmp_path_factory.mktemp("probes")
    _run(root / "run-1", _tiny(block_size=32))
    runs = []
    for i, (dtype, limit) in enumerate([("float32", 16), ("float16", 16), ("float16", 32)], start=2):
        spec = probe.build_probe_spec({
            "model_source": "char_snapshot", "snapshot_run_id": "run-1", "snapshot_tag": "final",
            "prompt": "1234" * 9 + "汉", "device": "cpu", "max_new_tokens": 2,
            "max_seq_len": limit, "dtype": dtype, "apply_chat_template": True,
        }, root)
        runs.append(_run(root / f"run-{i}", spec, probe._run_subprocess))
    return root, runs


def test_probe_control_uses_measured_precision_and_effective_input(probes):
    root, (a, b, c) = probes
    precision = compare_runs([a, b])
    assert precision["control_status"] == "identical" and "精度未变化" in precision["control_message"]
    assert compare_runs([b, c])["changed_keys"] == ["config.max_seq_len"]
    recorded = probe.read_probe_overview(root / "run-3")
    resolved = recorded["resolved"]
    assert b["summary"]["resolved"] == resolved
    assert resolved["dtype"] == "float32" and b["spec"]["config"]["dtype"] == "float16"
    assert resolved["truncated"] and resolved["original_prompt_tokens"] == 36
    assert resolved["prompt_tokens"] == 14 and resolved["dropped_chars"] == 1
    assert not resolved["apply_chat_template"] and resolved["device"] == "cpu"
    assert len(resolved["fingerprint"]) == len(resolved["input_sha256"]) == 64
    assert recorded["timing"]["capture_s"] >= 0
    assert recorded["timing"]["total_s"] >= recorded["timing"]["probe_forward_s"]
    assert b["summary"]["tensor_bytes"] > 0


def test_probe_unknown_or_different_execution_evidence_never_claims_repeat(probes):
    _, (a, b, _) = probes
    assert compare_runs([a, {"spec": b["spec"]}])["control_status"] == "unverified"
    changed = deepcopy(b)
    changed["summary"]["resolved"]["input_sha256"] = "f" * 64
    assert compare_runs([a, changed])["changed_keys"] == ["resolved.input_sha256"]
    changed = deepcopy(b)
    changed["summary"]["resolved"]["fingerprint"] = "e" * 64
    assert compare_runs([a, changed])["changed_keys"] == ["model.fingerprint"]


def test_probe_effective_devices_are_checked_even_when_requests_match(probes):
    _, (a, b, _) = probes
    changed = deepcopy(b)
    changed["summary"]["resolved"].update(dtype="float16", device="cuda")
    diff = compare_runs([a, changed])
    assert diff["control_status"] == "multi_variable"
    assert set(diff["changed_keys"]) == {"config.dtype", "env.device"}


def test_prompt_change_behind_same_truncation_cannot_claim_control(probes):
    _, (a, b, _) = probes
    changed = deepcopy(b)
    changed["spec"]["input"]["prompt"] += "2345"
    assert compare_runs([a, changed])["control_status"] == "identical"


def test_same_checkpoint_under_different_local_identifier_is_still_a_repeat(probes):
    _, (a, b, _) = probes
    changed = deepcopy(b)
    changed["spec"]["model"].update(name="char-tf-1L-1H-16D@run-0011:final", snapshot_run_id="run-0011")
    assert compare_runs([a, changed])["control_status"] == "identical"


def test_probe_does_not_compare_temperature_when_no_token_was_sampled(probes):
    root, (a, _, _) = probes
    from latentlab.experiments import probe_request

    req = {**probe_request(a["spec"]), "max_new_tokens": 0}
    runs = [_run(root / f"run-{i}", probe.build_probe_spec({**req, "temperature": temp}, root), probe._run_subprocess)
            for i, temp in enumerate((.5, .9), start=5)]
    assert compare_runs(runs)["control_status"] == "identical"


def test_char_snapshot_dtype_is_not_sweepable_and_hub_clone_is_pinned(probes):
    from latentlab.experiments import probe_request, supported_probe_dtypes

    _, (a, _, _) = probes
    assert supported_probe_dtypes(a["spec"]) == ["float32"]
    hub = deepcopy(a["spec"])
    hub["model"] = {"source_type": "hf_hub", "name": "org/tiny", "revision": "main"}
    assert supported_probe_dtypes(hub) == ["float32"]
    assert probe_request(hub, {"commit_hash": "b" * 40})["revision"] == "b" * 40


def test_new_probe_slice_uses_mmap_and_matches_old_npz(probes, tmp_path, monkeypatch):
    import numpy as np

    root, _ = probes
    modern = root / "run-2"
    art = modern / "artifacts"
    assert (art / "probe_attention.npy").exists() and not (art / "probe_tensors.npz").exists()
    legacy = tmp_path / "run-5"
    old = legacy / "artifacts"
    old.mkdir(parents=True)
    overview = probe.read_probe_overview(modern)
    write_json(old / "probe_overview.json", {**overview, "run_id": "run-5"})
    att = np.load(art / "probe_attention.npy")
    norms = np.load(art / "probe_token_norms.npy")
    np.savez_compressed(old / "probe_tensors.npz", attention=att, token_norms=norms)
    expected = probe.read_token_drilldown(legacy, 7, layer=0)
    old_matrix = probe.read_attention_slice(legacy, 0, 0)["matrix"]
    load = np.load

    def guard(path, *args, **kwargs):
        if Path(path).name == "probe_attention.npy":
            assert kwargs.get("mmap_mode") == "r", "must not read full attention into memory"
        return load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guard)
    result = probe.read_token_drilldown(modern, 7, layer=0)
    assert result["run_id"] == "run-2" and result["selected_layer"] == 0
    for key in ("head_entropies_at_pos", "incoming_mass_by_layer", "layer_norms", "heads_weights_at_layer"):
        assert result[key] == expected[key]
    matrix = probe.read_attention_slice(modern, 0, 0)
    assert matrix["run_id"] == "run-2" and matrix["matrix"] == old_matrix
