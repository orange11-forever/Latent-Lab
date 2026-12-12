"""链路 B（训练）：独立子进程运行的 PyTorch 小型字符级 Transformer 实验器。

运行方式：
    python -m latentlab.trainer <run_dir>

子进程只往自己的 run_dir 写事件与快照，崩溃或被终止时已有记录完全保留。
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any

from .checkpoints import MAX_INTERMEDIATE, replay_input, replay_steps, retire_weights, save_weights, training_corpus
from .corpus import PRESETS, load_corpus
from .experiments import TrainingExtrema, validation_plan
from .jobs import ProcessManager, exclusive_worker
from .store import RunWriter, read_json


def torch_status() -> dict[str, Any]:
    """查询本机 PyTorch 与 GPU 状态；未安装或加载失败时返回原因而不抛异常。"""
    try:
        import torch  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        return {"available": False, "error": f"PyTorch 不可用：{e}"}

    try:
        props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() and torch.cuda.device_count() else None
    except Exception:  # A CUDA runtime can be installed with no accessible device.
        props = None
    cuda = props is not None
    info: dict[str, Any] = {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "cuda_version": getattr(torch.version, "cuda", None),
        "device": "cuda" if cuda else "cpu",
        "datasets": [{"id": k, **v} for k, v in PRESETS.items()],
    }
    if cuda:
        info["gpu_name"] = props.name
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["vram_total_gb"] = round(total_b / (1024**3), 2)
            info["vram_used_gb"] = round((total_b - free_b) / (1024**3), 2)
        except Exception:  # noqa: BLE001
            info["vram_total_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def build_training_spec(req: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """构建冻结的训练实验配置；若为自定义文本，同时返回文本内容供保存到运行目录。"""
    st = torch_status()
    if not st.get("available"):
        raise RuntimeError(st.get("error", "PyTorch 未安装"))

    dataset_id = req.get("dataset_id") or "classical_cn"
    custom_text = req.get("custom_text")
    if custom_text is not None:
        custom_text = custom_text.replace("\r\n", "\n").replace("\r", "\n")
    corpus = load_corpus(dataset_id, custom_text=custom_text, file_path=req.get("file_path"),
                         data_split=req.get("data_split"))

    n_layer = int(req.get("n_layer", 4))
    n_head = int(req.get("n_head", 4))
    d_model = int(req.get("d_model", 128))
    dropout = float(req.get("dropout", 0.1))
    if min(n_layer, n_head, d_model) < 1:
        raise ValueError("层数、注意力头数和隐藏维度必须为正数")
    if d_model % n_head != 0:
        raise ValueError(f"d_model ({d_model}) 必须能被 n_head ({n_head}) 整除")

    lr = float(req.get("lr", 1e-3))
    lr_schedule = req.get("lr_schedule", "constant")
    if lr_schedule not in ("constant", "linear", "cosine"):
        raise ValueError("lr_schedule 只能为 constant、linear 或 cosine")
    batch_sampler = req.get("batch_sampler", "all_windows")
    if batch_sampler not in ("all_windows", "legacy_v02"):
        raise ValueError("未知训练窗口采样方式")
    batch_size = int(req.get("batch_size", 64))
    block_size = int(req.get("block_size", 128))
    steps = int(req.get("steps", 600))
    if min(steps, block_size, batch_size) < 1:
        raise ValueError("训练步数、序列长度和批大小必须为正数")
    weight_decay = float(req.get("weight_decay", 0.01))
    grad_clip = float(req.get("grad_clip", 0.0))
    if not all(math.isfinite(value) for value in (lr, weight_decay, grad_clip, dropout)):
        raise ValueError("学习率、权重衰减、梯度裁剪及 Dropout 必须为有限数值")
    if min(lr, weight_decay, grad_clip) < 0 or not 0 <= dropout <= 1:
        raise ValueError("学习率、权重衰减和梯度裁剪须非负，Dropout 须在 0 到 1 之间")
    seed = int(req.get("seed", 42))
    validation_mode = req.get("validation_mode") or "fixed_v1"
    if validation_mode not in {"fixed_v1", "legacy_v1"}:
        raise ValueError("未知验证采样方式")
    val_seed = int(req["val_seed"]) if req.get("val_seed") is not None else 20053
    val_samples = int(req["val_samples"]) if req.get("val_samples") is not None else 128
    if not 1 <= val_samples <= 4096:
        raise ValueError("验证样本数需在 1 到 4096 之间")

    log_every = max(1, int(req.get("log_every", max(1, steps // 120))))
    val_every = max(10, int(req.get("val_every", max(20, steps // 12))))
    param_every = max(5, int(req.get("param_every", max(10, steps // 24))))

    requested_device = req.get("device") or ("cuda" if st.get("cuda_available") else "cpu")
    if requested_device not in {"cpu", "cuda"}:
        raise ValueError("设备只能为 cpu 或 cuda")
    if requested_device == "cuda" and not st.get("cuda_available"):
        requested_device = "cpu"

    spec = {
        "experiment_version": 2,
        "source": "pytorch",
        "kind": "training",
        "model": {
            "name": f"char-tf-{n_layer}L-{n_head}H-{d_model}D",
            "arch": "CharTransformer",
            "n_layer": n_layer,
            "n_head": n_head,
            "d_model": d_model,
            "dropout": dropout,
        },
        "input": {
            "dataset_id": corpus["id"],
            "name": corpus["name"],
            "sha256": corpus["sha256"],
            "chars": corpus["chars"],
            "data_split": corpus["data_split"],
            "train_chars": corpus["train_chars"],
            "vocab_size": corpus["vocab_size"],
        },
        "config": {
            "lr": lr,
            "lr_schedule": lr_schedule,
            "batch_sampler": batch_sampler,
            "validation_mode": validation_mode,
            "batch_size": batch_size,
            "block_size": block_size,
            "steps": steps,
            "optimizer": "AdamW",
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "seed": seed,
            # 测试崩溃/卡住恢复能力的可选注入开关（默认关闭）
            "fault_inject": req.get("fault_inject") or None,
        },
        "capture": {
            "method": "PyTorch 前向/反向钩子与参数快照",
            "log_every": log_every,
            "val_every": val_every,
            "param_every": param_every,
            "metrics": ["loss", "val_loss", "lr", "grad_norm", "layer_grad_norms", "param_update_norm", "param_dist_from_init"],
            "snapshots": ["init", "checkpoint", "best", "diverged", "final"],
            "replay": {
                **replay_input(corpus["text"], block_size),
                "max_intermediate": MAX_INTERMEDIATE,
                "steps": sorted(replay_steps(steps, val_every)),
            },
        },
        "environment": {
            "runtime": "PyTorch",
            "torch_version": st.get("torch_version"),
            "cuda_version": st.get("cuda_version"),
            "requested_device": req.get("device"),
            "device": requested_device,
            "gpu_name": st.get("gpu_name") if requested_device == "cuda" else None,
        },
    }
    if validation_mode == "fixed_v1":
        spec["config"].update(val_seed=val_seed, val_samples=val_samples)
        spec["capture"]["validation"] = validation_plan(spec)
    saved_text = corpus["text"] if dataset_id == "custom" else None
    return spec, saved_text


class TrainingManager(ProcessManager):
    module = "latentlab.trainer"
    label = "训练"


# ==================== 子进程内部训练逻辑 ====================

def _step_lr(base: float, schedule: str, step: int, steps: int) -> float:
    if not math.isfinite(base):
        raise ValueError("学习率必须为有限数值")
    if schedule == "constant" or steps == 1:
        return base
    progress = (step - 1) / (steps - 1)
    if schedule == "linear":
        return base * (1 - progress)
    if schedule == "cosine":
        return base * ((1 + math.cos(math.pi * progress)) / 2)
    raise ValueError(f"未知 lr_schedule：{schedule}")


def _metric(value: float, digits: int) -> float | None:
    return round(value, digits) if math.isfinite(value) else None


@exclusive_worker
def _run_subprocess(run_dir: Path) -> int:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from .char_model import CharTransformer

    w = RunWriter(run_dir)
    spec = read_json(run_dir / "spec.json")
    if not spec:
        w.status("failed", error="缺少 spec.json")
        w.close()
        return 1

    t0 = time.perf_counter()
    completed_steps = 0

    try:
        w.status("running", phase="training")
        cfg = spec["config"]
        cap = spec["capture"]

        corpus = training_corpus(run_dir, spec)
        text = corpus["text"]
        chars = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        split = corpus["train_chars"]
        train_data, val_data = data[:split], data[split:]

        device_str = spec["environment"].get("device") or "cpu"
        if device_str == "cuda" and not torch_status()["cuda_available"]:
            device_str = "cpu"
        device = torch.device(device_str)

        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        block_size = int(cfg["block_size"])
        batch_size = int(cfg["batch_size"])
        model = CharTransformer.from_spec(spec).to(device)

        groups = model.layer_groups()
        group_names = [g[0] for g in groups]
        total_params = sum(p.numel() for p in model.parameters())

        # 独立采样随机数生成器：保证同种子的不同实验每一步抽到完全相同的训练批次
        train_gen = torch.Generator(device="cpu").manual_seed(seed + 10007)
        validation_mode = cfg.get("validation_mode", "legacy_v1")
        validation_sha256 = None

        def draw_indices(source_data: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
            length = min(block_size, len(source_data) - 1)
            starts = len(source_data) - length
            if cfg.get("batch_sampler", "legacy_v02") == "legacy_v02":
                # v0.2 omitted the last valid window. Preserve the seeded sequence on clone.
                starts = max(1, starts - 1)
            return torch.randint(0, starts, (batch_size,), generator=gen)

        if validation_mode == "fixed_v1":
            if not isinstance(cap.get("validation"), dict):
                raise ValueError("缺少冻结验证窗口")
            plan = validation_plan(spec, cap["validation"])
            validation_sha256 = plan["sha256"]
            val_seed = cfg["val_seed"]
            val_indices = torch.tensor(plan["indices"], dtype=torch.long).split(16)
        elif validation_mode == "legacy_v1":
            val_seed = seed + 20011
            val_gen = torch.Generator(device="cpu").manual_seed(val_seed)
            val_indices = [draw_indices(val_data, val_gen) for _ in range(8)]
        else:
            raise ValueError("未知验证采样方式")
        val_samples = sum(len(ix) for ix in val_indices)

        def get_batch(source_data: torch.Tensor, ix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            length = min(block_size, len(source_data) - 1)
            windows = source_data.unfold(0, length + 1, 1).index_select(0, ix).to(device)
            return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()

        @torch.no_grad()
        def eval_val_and_sample() -> tuple[float, str]:
            model.eval()
            loss_sum = 0.
            for ix in val_indices:
                vx, vy = get_batch(val_data, ix)
                _, vloss = model(vx, vy)
                # The last microbatch may be shorter.
                loss_sum += float(vloss.item()) * len(ix)
            mean_val = loss_sum / val_samples

            # 生成一段简短示例文本，直观展示当前参数下的输出状态
            sample_gen = torch.Generator(device=device.type).manual_seed(seed + 30013)
            ctx = train_data[:8].unsqueeze(0).to(device)
            for _ in range(48):
                cond = ctx[:, -block_size:]
                logits, _ = model(cond)
                probs = F.softmax(logits[:, -1, :], dim=-1)
                if torch.isnan(probs).any() or torch.isinf(probs).any():
                    break
                nxt = torch.multinomial(probs, num_samples=1, generator=sample_gen)
                ctx = torch.cat([ctx, nxt], dim=1)
            sample_txt = "".join(itos[int(i)] for i in ctx[0].tolist())
            model.train()
            return mean_val, sample_txt

        def layer_weight_stats() -> dict[str, dict[str, float | None]]:
            stats: dict[str, dict[str, float | None]] = {}
            with torch.no_grad():
                for name, params in groups:
                    flat = torch.cat([p.detach().double().view(-1) for p in params])
                    stats[name] = {
                        "mean": _metric(flat.mean().item(), 6),
                        "std": _metric(flat.std().item(), 6),
                        "l2": _metric(torch.linalg.vector_norm(flat).item(), 4),
                        "max_abs": _metric(flat.abs().max().item(), 5),
                    }
            return stats

        checkpoint_dir = run_dir / "artifacts" / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        retained = replay_steps(int(cfg["steps"]), int(cap["val_every"]))
        best_step = None
        digests: dict[int, str] = {}

        def save_snapshot(tag: str, step_num: int, loss_val: float | None, val_loss_val: float | None) -> None:
            nonlocal best_step
            path = checkpoint_dir / f"step-{step_num}.pt"
            lstats = layer_weight_stats()
            payload = {
                "tag": tag, "step": step_num, "loss": loss_val, "val_loss": val_loss_val,
                "run_id": spec["id"], "dataset_sha256": spec["input"]["sha256"], "chars": chars,
                "layer_stats": lstats,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            if not path.exists():
                save_weights(path, payload)
            if step_num not in digests:
                with path.open("rb") as stream:
                    digests[step_num] = hashlib.file_digest(stream, "sha256").hexdigest()
            if tag != "checkpoint":
                save_weights(run_dir / "artifacts" / f"snap_{tag}.pt", payload)
            w.event({
                "type": "snapshot",
                "step": step_num,
                "t": round(time.perf_counter() - t0, 3),
                "tag": tag,
                "file": path.relative_to(run_dir).as_posix(),
                "sha256": digests[step_num],
                "loss": loss_val,
                "val_loss": val_loss_val,
                "layer_stats": lstats,
            })
            if tag == "diverged":
                retained.add(step_num)
            if tag == "best":
                previous = best_step
                best_step = step_num
                if previous is not None and previous not in retained and previous != best_step:
                    retire_weights(checkpoint_dir / f"step-{previous}.pt")
                    digests.pop(previous, None)

        def validate_at(step_num: int, train_loss: float | None) -> float:
            val_loss, sample = eval_val_and_sample()
            if not math.isfinite(val_loss):
                save_snapshot("diverged", step_num, train_loss, None)
                raise FloatingPointError(f"第 {step_num} 步验证损失出现 NaN/Inf，已保留发散权重")
            w.event({
                "type": "val", "step": step_num, "t": round(time.perf_counter() - t0, 3),
                "val_loss": round(val_loss, 5), "sample": sample,
                "val_samples": val_samples, "validation_sha256": validation_sha256,
            })
            return val_loss

        # 记录初始权重副本，用于计算参数移动距离
        init_flat = {
            name: torch.cat([p.detach().float().clone().view(-1) for p in params])
            for name, params in groups
        }
        prev_flat = {k: v.clone() for k, v in init_flat.items()}

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
        )

        steps = int(cfg["steps"])
        lr_schedule = cfg.get("lr_schedule", "constant")
        log_every = int(cap["log_every"])
        val_every = int(cap["val_every"])
        param_every = int(cap["param_every"])
        grad_clip = float(cfg.get("grad_clip") or 0.0)
        fault_inject = cfg.get("fault_inject")
        extrema = TrainingExtrema()

        w.event({
            "type": "start",
            "t": 0.0,
            "params": total_params,
            "total_steps": steps,
            "layer_groups": group_names,
            "device": str(device),
            "vocab_size": len(chars),
            "extrema_scope": "all_steps",
            "resolved": {
                "device": str(device), "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
                "batch_sampler": cfg.get("batch_sampler", "legacy_v02"),
                "data_split": corpus["data_split"], "validation_mode": validation_mode,
                "val_seed": val_seed, "val_samples": val_samples, "val_every": val_every,
                "validation_sha256": validation_sha256,
                "validation_window": min(block_size, len(val_data) - 1),
            },
        })

        init_val_loss = validate_at(0, None)
        save_snapshot("init", 0, None, round(init_val_loss, 5))
        save_snapshot("best", 0, None, round(init_val_loss, 5))
        best_val = init_val_loss
        diverged_saved = False

        for step in range(1, steps + 1):
            if (run_dir / "cancel.flag").exists():
                w.event({"type": "error", "status": "cancelled", "t": round(time.perf_counter() - t0, 3),
                         "message": f"用户在第 {step} 步取消"})
                w.status("cancelled", last_step=completed_steps)
                w.close()
                return 0

            if fault_inject == "crash_midway" and step == max(2, steps // 2):
                raise RuntimeError(f"故障演练：在第 {step} 步模拟运行中断")

            xb, yb = get_batch(train_data, draw_indices(train_data, train_gen))
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(xb, yb)
            loss_val = float(loss.item())

            if math.isnan(loss_val) or math.isinf(loss_val):
                save_snapshot("diverged", step - 1, None, None)
                msg = f"第 {step} 步损失出现 NaN/Inf，训练发散并已自动停止（前 {step - 1} 步数据完整保留）"
                w.event({"type": "error", "step": step, "t": round(time.perf_counter() - t0, 3), "message": msg})
                w.status("failed", error=msg, last_step=step)
                w.close()
                return 1

            loss.backward()

            # 分层计算裁剪前的真实梯度范数
            layer_grads: dict[str, float] = {}
            sq_total = 0.0
            grad_bad = False
            for name, params in groups:
                sq = 0.0
                for p in params:
                    if p.grad is not None:
                        gn = float(torch.linalg.vector_norm(p.grad.detach().float()).item())
                        if math.isnan(gn) or math.isinf(gn):
                            grad_bad = True
                        sq += gn * gn
                lg = math.sqrt(sq)
                layer_grads[name] = round(lg, 5)
                sq_total += sq
            total_grad = math.sqrt(sq_total)

            if grad_bad or math.isnan(total_grad) or math.isinf(total_grad):
                save_snapshot("diverged", step - 1, round(loss_val, 5), None)
                msg = f"第 {step} 步梯度出现 NaN/Inf，训练发散并已自动停止（前 {step - 1} 步数据完整保留）"
                w.event({"type": "error", "step": step, "t": round(time.perf_counter() - t0, 3), "message": msg})
                w.status("failed", error=msg, last_step=step)
                w.close()
                return 1

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            lr = _step_lr(float(cfg["lr"]), lr_schedule, step, steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            completed_steps = step
            applied_lr = float(optimizer.param_groups[0]["lr"])

            if not diverged_saved and loss_val > max(init_val_loss * 3.0, 12.0):
                save_snapshot("diverged", step, round(loss_val, 5), None)
                diverged_saved = True

            # Keep the layer chart sparse while recording every scalar in the journal.
            metrics = {"loss": round(loss_val, 5), "grad_norm": round(total_grad, 5)}
            extrema.record(step, **metrics)
            chart_point = step == 1 or step % log_every == 0 or step == steps
            w.event({
                "type": "step" if chart_point else "lr", "step": step,
                "lr": applied_lr, "t": round(time.perf_counter() - t0, 3), **metrics,
                **({"layers": layer_grads} if chart_point else {}),
            })

            if step % param_every == 0 or step == steps:
                with torch.no_grad():
                    cur_flat = {
                        name: torch.cat([p.detach().float().view(-1) for p in params])
                        for name, params in groups
                    }
                    step_sq = 0.0
                    init_sq = 0.0
                    layer_dists: dict[str, float | None] = {}
                    for name in group_names:
                        current = cur_flat[name].double()
                        d_prev = torch.linalg.vector_norm(current - prev_flat[name]).item()
                        d_init = torch.linalg.vector_norm(current - init_flat[name]).item()
                        step_sq += d_prev * d_prev
                        init_sq += d_init * d_init
                        layer_dists[name] = _metric(d_init, 5)
                    prev_flat = cur_flat
                w.event({
                    "type": "param",
                    "step": step,
                    "t": round(time.perf_counter() - t0, 3),
                    "update_norm": _metric(math.sqrt(step_sq), 5),
                    "dist_from_init": _metric(math.sqrt(init_sq), 5),
                    "layers": layer_dists,
                })

            if step % val_every == 0 or step == steps:
                vloss = validate_at(step, round(loss_val, 5))
                if step in retained and step < steps:
                    save_snapshot("checkpoint", step, round(loss_val, 5), round(vloss, 5))
                if vloss < best_val:
                    best_val = vloss
                    save_snapshot("best", step, round(loss_val, 5), round(vloss, 5))

        save_snapshot("final", steps, round(loss_val, 5), round(vloss, 5))
        w.status("done", last_step=steps, extrema=vars(extrema))
        w.close()
        return 0
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        w.event({"type": "error", "t": round(time.perf_counter() - t0, 3), "message": msg})
        w.status("failed", error=msg, last_step=completed_steps)
        w.close()
        return 1


if __name__ == "__main__":
    sys.exit(_run_subprocess(Path(sys.argv[1])))
