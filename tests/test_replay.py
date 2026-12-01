import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

from latentlab.store import read_json, write_json
from latentlab.trainer import _run_subprocess, build_training_spec


def train_at(directory, *, text=None, legacy=False, expected_exit=0, **config):
    spec, corpus = build_training_spec({
        "dataset_id": "custom",
        "custom_text": text or "abbabaab" * 128,
        "n_layer": 1, "n_head": 2, "d_model": 4, "block_size": 6,
        "batch_size": 2, "dropout": 0.4, "steps": 5, "log_every": 3,
        "val_every": 10, "param_every": 5, "seed": 16, "device": "cpu",
        **config,
    })
    spec["id"] = directory.name
    if legacy:
        spec["config"].pop("lr_schedule", None)
        spec["capture"].pop("replay", None)
    (directory / "artifacts").mkdir(parents=True)
    write_json(directory / "spec.json", spec)
    (directory / "corpus.txt").write_text(corpus, encoding="utf-8")
    assert _run_subprocess(directory) == expected_exit, read_json(directory / "status.json")
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    return spec, events


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workloads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize(("schedule", "factors"), [
    ("constant", [1, 1, 1, 1, 1]),
    ("linear", [1, .75, .5, .25, 0]),
    ("cosine", [1, (2 + math.sqrt(2)) / 4, .5, (2 - math.sqrt(2)) / 4, 0]),
])
def test_every_applied_learning_rate_survives_sparse_logging(tmp_path, schedule, factors):
    spec, events = train_at(tmp_path / "run-1", lr=.02, lr_schedule=schedule)
    assert spec["config"].get("lr_schedule") == schedule
    applied = [ev for ev in events if ev["type"] in {"step", "lr"}]
    assert [ev["step"] for ev in applied] == [1, 2, 3, 4, 5]
    assert [ev["lr"] for ev in applied] == pytest.approx([.02 * f for f in factors])


def test_terminal_zero_learning_rate_applies_no_second_weight_update(tmp_path):
    one, two = tmp_path / "run-1", tmp_path / "run-2"
    train_at(one, legacy=True, steps=1, lr=.1)
    train_at(two, steps=2, lr=.1, lr_schedule="linear")
    initial = torch.load(one / "artifacts/snap_init.pt", weights_only=True)["state_dict"]
    a, b = [torch.load(d / "artifacts/snap_final.pt", weights_only=True)["state_dict"] for d in (one, two)]
    assert not torch.equal(initial["head.weight"], a["head.weight"])
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_unknown_learning_rate_schedule_fails_before_launch():
    with pytest.raises(ValueError, match="lr_schedule"):
        build_training_spec({"lr_schedule": "unknown"})


def test_checkpoints_survive_a_validation_loss_regression(tmp_path):
    run = tmp_path / "run-1"
    _, events = train_at(run, text="ab" * 900 + "cd" * 100, steps=25, lr=.04)
    vals = {event["step"]: event["val_loss"] for event in events if event["type"] == "val"}
    assert vals[25] > min(vals.values())
    final = torch.load(run / "artifacts/snap_final.pt", weights_only=True)
    assert final["val_loss"] == vals[25]
    from latentlab.replay import read_replay
    points = read_replay(run)["checkpoints"]
    assert [row["step"] for row in points if row["available"]] == [0, 10, 20, 25]
    for row in points:
        saved = torch.load(run / f"artifacts/checkpoints/{row['id']}.pt", weights_only=True)
        assert saved["step"] == row["step"]
        assert saved["run_id"] == "run-1"
        assert saved["val_loss"] == row["val_loss"] == vals[row["step"]]


def test_long_training_bounds_storage_and_keeps_original_steps(tmp_path):
    run = tmp_path / "run-1"
    _, events = train_at(run, steps=150, lr=.003)
    files = list((run / "artifacts/checkpoints").glob("*.pt"))
    assert 3 <= len(files) <= 16
    for ev in (e for e in events if e["type"] == "snapshot"):
        path = run / ev["file"]
        if path.exists():
            assert torch.load(path, weights_only=True)["step"] == ev["step"]
    assert (run / "artifacts/snap_best.pt").is_file()


@pytest.fixture
def old_run(tmp_path):
    run = tmp_path / "run-1"
    spec, _ = train_at(run, legacy=True, steps=1)
    # Re-create the v0.2 format, including repeated best events sharing one file.
    for file in (run / "artifacts/checkpoints").glob("*.pt"):
        file.unlink()
    saved = torch.load(run / "artifacts/snap_init.pt", weights_only=True)
    before = {k: v.float() for k, v in saved["state_dict"].items()}
    after = {k: v.clone() for k, v in before.items()}
    after["blocks.0.attn.qkv.weight"][2, 1] += 3
    after["blocks.0.ln2.bias"][0] += 4
    # This derived buffer still masks exactly the same positions.
    key = "blocks.0.attn.mask"
    mask = torch.ones(6, 6).tril().view(1, 1, 6, 6)
    before[key], after[key] = mask, 2 * mask
    events = []
    for step, tag, value in [(0, "init", 2.), (3, "best", 1.), (5, "best", .8), (8, "final", .8)]:
        rel = f"artifacts/snap_{tag}.pt"
        torch.save({"step": step, "tag": tag, "loss": value, "val_loss": value,
                    "state_dict": before if step == 0 else after}, run / rel)
        events.append({"type": "snapshot", "step": step, "tag": tag, "file": rel, "loss": value, "val_loss": value})
    events.append({"type": "val", "step": 8, "val_loss": 1.7})
    with (run / "events.jsonl").open("w", encoding="utf-8") as out:
        for event in events:
            out.write(json.dumps(event) + "\n")
        out.write('{"type": "snapshot"')  # Interrupted writer, no complete event.
    return run, spec, before, after


def test_legacy_best_never_exposes_overwritten_weights_and_uses_observed_final_loss(old_run):
    from latentlab.replay import read_replay, compare_replay
    run = old_run[0]
    rows = read_replay(run)["checkpoints"]
    assert [(r["step"], r["available"]) for r in rows] == [(0, True), (3, False), (5, True), (8, True)]
    assert rows[1]["reason"]
    assert rows[0]["loss"] is None and rows[0]["val_loss"] == 2.
    assert rows[-1]["val_loss"] == 1.7
    with pytest.raises(ValueError):
        compare_replay(run, "step-0", "step-3")


def head_one_matrix(state, token_ids):
    idx = torch.tensor(token_ids)
    position = torch.arange(len(idx))
    x = state["tok_emb.weight"][idx] + state["pos_emb.weight"][position]
    x = F.layer_norm(x, (4,), state["blocks.0.ln1.weight"], state["blocks.0.ln1.bias"])
    q, k, _ = F.linear(x, state["blocks.0.attn.qkv.weight"], state["blocks.0.attn.qkv.bias"]).chunk(3, dim=-1)
    scores = (q[:, 2:] @ k[:, 2:].T) / math.sqrt(2)
    return torch.softmax(scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf), dim=-1)


def test_replay_uses_real_group_weights_and_selected_head_on_identical_tokens(old_run):
    from latentlab.replay import compare_replay
    run, _, before, after = old_run
    replay = compare_replay(run, "step-0", "step-8", layer=0, head=1)
    assert replay == compare_replay(run, "step-0", "step-8", layer=0, head=1)
    assert replay["input_text"] == "abbaba"
    assert [t["text"] for t in replay["tokens"]] == list("abbaba")
    ids = [t["id"] for t in replay["tokens"]]
    assert ids == [0, 1, 1, 0, 1, 0]
    norms = {d["name"]: d["l2"] for d in replay["weight_deltas"]}
    assert norms == pytest.approx({"embed": 0., "L0.attn": 3., "L0.mlp": 4., "head": 0.})
    a, b = head_one_matrix(before, ids), head_one_matrix(after, ids)
    assert not torch.allclose(a, b)
    for field, expected in [("before", a), ("after", b), ("delta", b - a)]:
        torch.testing.assert_close(torch.tensor(replay["attention"][field]), expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(("before", "after", "layer", "head"), [
    ("step-0", "step-8", 1, 0), ("step-0", "step-8", 0, -1),
    ("step-8", "step-0", 0, 0), ("step-0", "step-0", 0, 0),
    ("../snap_init.pt", "step-8", 0, 0), ("step-0", "step-9", 0, 0),
])
def test_invalid_replay_selections_are_rejected(old_run, before, after, layer, head):
    from latentlab.replay import compare_replay
    with pytest.raises(ValueError):
        compare_replay(old_run[0], before, after, layer, head)


def test_missing_damaged_and_foreign_weights_never_generate_comparisons(old_run):
    from latentlab.replay import compare_replay, read_replay
    run, spec, _, after = old_run
    path = run / "artifacts/snap_final.pt"
    path.unlink()
    assert not read_replay(run)["checkpoints"][-1]["available"]
    path.write_bytes(b"interrupted")
    with pytest.raises(ValueError):
        compare_replay(run, "step-0", "step-8")
    torch.save({"run_id": "run-2", "step": 8, "tag": "final", "state_dict": after}, path)
    with pytest.raises(ValueError):
        compare_replay(run, "step-0", "step-8")
    write_json(run / "spec.json", {**spec, "source": "ollama"})
    with pytest.raises(ValueError):
        read_replay(run)


def test_legacy_replay_rejects_a_changed_custom_vocabulary(old_run):
    from latentlab.replay import compare_replay
    run = old_run[0]
    (run / "corpus.txt").write_text("xy" * 512, encoding="utf-8")
    with pytest.raises(ValueError):
        compare_replay(run, "step-0", "step-8")


def test_custom_replay_freezes_canonical_newlines_and_survives_missing_corpus(tmp_path):
    from latentlab.replay import compare_replay
    run = tmp_path / "run-1"
    spec, _ = train_at(run, text="ab\r\nc\r" * 128, steps=1)
    assert spec["input"]["sha256"] == hashlib.sha256(("ab\nc\n" * 128).encode()).hexdigest()
    (run / "corpus.txt").unlink()
    assert compare_replay(run, "step-0", "step-1")["input_text"] == "ab\nc\na"


def test_frozen_legacy_probe_rejects_a_replaced_best_file(old_run):
    from latentlab.probe import _run_subprocess as run_probe, build_probe_spec
    run, _, weights, _ = old_run
    spec = build_probe_spec({
        "model_source": "char_snapshot", "snapshot_run_id": run.name,
        "snapshot_tag": "best", "prompt": "ab", "device": "cpu", "max_new_tokens": 0,
    }, run.parent)
    probe = run.parent / "run-2"
    (probe / "artifacts").mkdir(parents=True)
    write_json(probe / "spec.json", {"id": probe.name, **spec})
    torch.save({"step": 9, "tag": "best", "state_dict": weights}, run / "artifacts/snap_best.pt")
    assert run_probe(probe) == 1
    assert "指纹" in read_json(probe / "status.json")["error"]


def test_unloadable_weights_are_marked_unavailable_even_in_a_valid_archive(old_run):
    from latentlab.replay import read_replay
    run, _, _, after = old_run
    invalid = {**after, "head.weight": torch.zeros(3, 4)}
    torch.save({"step": 8, "tag": "final", "state_dict": invalid}, run / "artifacts/snap_final.pt")
    assert not read_replay(run)["checkpoints"][-1]["available"]


def test_archived_weight_replacement_with_same_shape_and_step_is_detected(tmp_path):
    from latentlab.replay import compare_replay
    run = tmp_path / "run-1"
    train_at(run, steps=1)
    path = run / "artifacts/checkpoints/step-1.pt"
    saved = torch.load(path, weights_only=True)
    saved["state_dict"]["head.weight"].zero_()
    torch.save(saved, path)
    with pytest.raises(ValueError, match="指纹"):
        compare_replay(run, "step-0", "step-1")


@pytest.mark.skipif(os.name != "nt", reason="Windows holds a sharing lock on an open archive")
def test_snapshot_writer_finishes_after_a_concurrent_reader_releases_the_old_file(tmp_path):
    from latentlab.checkpoints import save_weights
    import time
    path = tmp_path / "snap_best.pt"
    save_weights(path, {"step": 1})
    with ThreadPoolExecutor(max_workers=1) as pool:
        with path.open("rb") as old_file:
            update = pool.submit(save_weights, path, {"step": 2})
            time.sleep(.12)
            assert torch.load(old_file, weights_only=True)["step"] == 1
        update.result()
    assert torch.load(path, weights_only=True)["step"] == 2


def test_cuda_runtime_with_zero_visible_devices_keeps_cpu_training_available(monkeypatch):
    from latentlab.trainer import torch_status
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    def hidden_device(index):
        raise AssertionError("Invalid device id")

    monkeypatch.setattr(torch.cuda, "get_device_properties", hidden_device)
    status = torch_status()
    assert status["available"] and not status["cuda_available"] and status["device"] == "cpu"


@pytest.mark.parametrize("decay", [.01, 1e20])
def test_diverged_validation_preserves_a_strict_json_history_and_final_weights(tmp_path, decay):
    from latentlab.replay import read_replay
    run = tmp_path / "run-1"
    _, events = train_at(run, steps=1, lr=1e20, weight_decay=decay, expected_exit=1)
    assert read_json(run / "status.json")["status"] == "failed"
    json.dumps(events, allow_nan=False)
    assert not any(e["type"] == "val" and e["step"] == 1 for e in events)
    assert any(e["type"] == "error" and "验证损失" in e["message"] for e in events)
    assert any(e["type"] == "snapshot" and e["tag"] == "diverged" and e["step"] == 1 for e in events)
    assert (run / "artifacts/snap_diverged.pt").is_file()
    assert not (run / "artifacts/snap_final.pt").exists()
    json.dumps(read_replay(run), allow_nan=False)


def test_cloned_probe_keeps_the_chosen_archived_best_step(tmp_path):
    from latentlab.probe import build_probe_spec
    run = tmp_path / "run-1"
    train_at(run, steps=1)
    final = torch.load(run / "artifacts/snap_final.pt", weights_only=True)
    torch.save({**final, "tag": "best"}, run / "artifacts/snap_best.pt")
    with (run / "artifacts/checkpoints/step-0.pt").open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()[:16]
    spec = build_probe_spec({
        "model_source": "char_snapshot", "snapshot_run_id": run.name, "snapshot_tag": "best",
        "snapshot_step": 0, "snapshot_fingerprint": fingerprint, "prompt": "ab", "device": "cpu",
    }, run.parent)
    assert spec["model"]["snapshot_step"] == 0
    assert spec["model"]["fingerprint"] == fingerprint


def test_cloned_legacy_probe_with_expired_fingerprint_fails_before_launch(old_run):
    from latentlab.probe import build_probe_spec
    run = old_run[0]
    with pytest.raises(ValueError, match="指纹"):
        build_probe_spec({
            "model_source": "char_snapshot", "snapshot_run_id": run.name, "snapshot_tag": "best",
            "snapshot_fingerprint": "abcdef0123456789", "prompt": "ab", "device": "cpu",
        }, run.parent)


def test_minimum_custom_text_trains_with_a_shorter_validation_context(tmp_path):
    run = tmp_path / "run-1"
    _, events = train_at(run, text="ab" * 128, block_size=128, steps=1)
    assert [e["step"] for e in events if e["type"] == "val"] == [0, 1]
    assert {e["tag"] for e in events if e["type"] == "snapshot"} >= {"init", "final"}


def test_corpus_without_a_validation_token_pair_is_rejected_before_launch(tmp_path):
    short = tmp_path / "short.txt"
    short.write_text("abcdef", encoding="utf-8")
    with pytest.raises(ValueError):
        build_training_spec({"dataset_id": "custom", "file_path": str(short)})
