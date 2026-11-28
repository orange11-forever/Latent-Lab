"""链路 B（训练）：独立子进程运行的 PyTorch 小型字符级 Transformer 实验器。

运行方式：
    python -m latentlab.trainer <run_dir>

子进程只往自己的 run_dir 写事件与快照，崩溃或被终止时已有记录完全保留。
"""

from __future__ import annotations

import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .corpus import PRESETS, load_corpus
from .store import TERMINAL, RunWriter, read_json, write_json


def torch_status() -> dict[str, Any]:
    """查询本机 PyTorch 与 GPU 状态；未安装或加载失败时返回原因而不抛异常。"""
    try:
        import torch  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        return {"available": False, "error": f"PyTorch 不可用：{e}"}

    cuda = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "cuda_version": getattr(torch.version, "cuda", None),
        "device": "cuda" if cuda else "cpu",
        "datasets": [{"id": k, **v} for k, v in PRESETS.items()],
    }
    if cuda:
        try:
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["gpu_name"] = props.name
            info["vram_total_gb"] = round(total_b / (1024**3), 2)
            info["vram_used_gb"] = round((total_b - free_b) / (1024**3), 2)
        except Exception:  # noqa: BLE001
            info["gpu_name"] = torch.cuda.get_device_name(0)
    return info


def build_training_spec(req: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """构建冻结的训练实验配置；若为自定义文本，同时返回文本内容供保存到运行目录。"""
    st = torch_status()
    if not st.get("available"):
        raise RuntimeError(st.get("error", "PyTorch 未安装"))

    dataset_id = req.get("dataset_id") or "classical_cn"
    corpus = load_corpus(dataset_id, custom_text=req.get("custom_text"), file_path=req.get("file_path"))

    n_layer = int(req.get("n_layer", 4))
    n_head = int(req.get("n_head", 4))
    d_model = int(req.get("d_model", 128))
    dropout = float(req.get("dropout", 0.1))
    if d_model % n_head != 0:
        raise ValueError(f"d_model ({d_model}) 必须能被 n_head ({n_head}) 整除")

    lr = float(req.get("lr", 1e-3))
    batch_size = int(req.get("batch_size", 64))
    block_size = int(req.get("block_size", 128))
    steps = int(req.get("steps", 600))
    weight_decay = float(req.get("weight_decay", 0.01))
    grad_clip = float(req.get("grad_clip", 0.0))
    seed = int(req.get("seed", 42))

    log_every = max(1, int(req.get("log_every", max(1, steps // 120))))
    val_every = max(10, int(req.get("val_every", max(20, steps // 12))))
    param_every = max(5, int(req.get("param_every", max(10, steps // 24))))

    requested_device = req.get("device") or ("cuda" if st.get("cuda_available") else "cpu")
    if requested_device == "cuda" and not st.get("cuda_available"):
        requested_device = "cpu"

    spec = {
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
            "vocab_size": corpus["vocab_size"],
        },
        "config": {
            "lr": lr,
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
            "metrics": ["loss", "val_loss", "grad_norm", "layer_grad_norms", "param_update_norm", "param_dist_from_init"],
            "snapshots": ["init", "best", "diverged", "final"],
        },
        "environment": {
            "runtime": "PyTorch",
            "torch_version": st.get("torch_version"),
            "cuda_version": st.get("cuda_version"),
            "device": requested_device,
            "gpu_name": st.get("gpu_name") if requested_device == "cuda" else None,
        },
    }
    saved_text = corpus["text"] if dataset_id == "custom" else None
    return spec, saved_text


class TrainingManager:
    """管理独立训练子进程的生命周期与异常退出巡检。"""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)
        self._procs: dict[str, tuple[subprocess.Popen, Path, Any]] = {}
        self._lock = threading.Lock()
        threading.Thread(target=self._reaper, daemon=True).start()

    def start(self, run_dir: Path, spec: dict[str, Any], custom_text: str | None = None) -> None:
        run_dir = Path(run_dir)
        if custom_text is not None:
            (run_dir / "corpus.txt").write_text(custom_text, encoding="utf-8")
        log_fp = open(run_dir / "stdout.log", "a", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "latentlab.trainer", str(run_dir)],
            cwd=str(self.project_root),
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        with self._lock:
            self._procs[spec["id"]] = (proc, run_dir, log_fp)

    def cancel(self, rid: str, run_dir: Path) -> bool:
        (Path(run_dir) / "cancel.flag").write_text("1", encoding="utf-8")
        with self._lock:
            entry = self._procs.get(rid)
        if entry:
            proc, _, _ = entry
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
            return True
        st = read_json(Path(run_dir) / "status.json", {}) or {}
        if st.get("status") not in TERMINAL:
            st["status"] = "cancelled"
            write_json(Path(run_dir) / "status.json", st)
            return True
        return False

    def _reaper(self) -> None:
        while True:
            time.sleep(1.0)
            with self._lock:
                items = list(self._procs.items())
            for rid, (proc, run_dir, log_fp) in items:
                rc = proc.poll()
                if rc is None:
                    continue
                log_fp.close()
                with self._lock:
                    self._procs.pop(rid, None)
                st = read_json(run_dir / "status.json", {}) or {}
                if st.get("status") not in TERMINAL:
                    msg = f"训练进程异常退出（退出码 {rc}），已保留中断前采集的数据"
                    w = RunWriter(run_dir)
                    w.event({"type": "error", "t": 0.0, "message": msg})
                    w.status("failed", error=msg, exit_code=rc)
                    w.close()


# ==================== 子进程内部训练逻辑 ====================

def _run_subprocess(run_dir: Path) -> int:
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    w = RunWriter(run_dir)
    spec = read_json(run_dir / "spec.json")
    if not spec:
        w.status("failed", error="缺少 spec.json")
        w.close()
        return 1

    t0 = time.perf_counter()

    class CausalSelfAttention(nn.Module):
        def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float):
            super().__init__()
            self.n_head = n_head
            self.head_dim = d_model // n_head
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.drop = nn.Dropout(dropout)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.drop(att)
            y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
            return self.drop(self.proj(y))

    class Block(nn.Module):
        def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

    class CharTransformer(nn.Module):
        def __init__(self, vocab_size: int, d_model: int, n_layer: int, n_head: int, block_size: int, dropout: float):
            super().__init__()
            self.block_size = block_size
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(block_size, d_model)
            self.drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList([Block(d_model, n_head, block_size, dropout) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size, bias=False)

        def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
            B, T = idx.shape
            pos = torch.arange(0, T, device=idx.device)
            x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
            for blk in self.blocks:
                x = blk(x)
            logits = self.head(self.ln_f(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

        def layer_groups(self) -> list[tuple[str, list[nn.Parameter]]]:
            groups: list[tuple[str, list[nn.Parameter]]] = [
                ("embed", list(self.tok_emb.parameters()) + list(self.pos_emb.parameters()))
            ]
            for i, blk in enumerate(self.blocks):
                groups.append((f"L{i}.attn", list(blk.ln1.parameters()) + list(blk.attn.parameters())))
                groups.append((f"L{i}.mlp", list(blk.ln2.parameters()) + list(blk.mlp.parameters())))
            groups.append(("head", list(self.ln_f.parameters()) + list(self.head.parameters())))
            return groups

    try:
        w.status("running")
        inp = spec["input"]
        cfg = spec["config"]
        mdl = spec["model"]
        cap = spec["capture"]

        if inp["dataset_id"] == "custom" and (run_dir / "corpus.txt").exists():
            corpus = load_corpus("custom", file_path=str(run_dir / "corpus.txt"))
        else:
            corpus = load_corpus(inp["dataset_id"])

        text = corpus["text"]
        chars = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        split = int(len(data) * 0.9)
        train_data, val_data = data[:split], data[split:]

        device_str = spec["environment"].get("device") or "cpu"
        if device_str == "cuda" and not torch.cuda.is_available():
            device_str = "cpu"
        device = torch.device(device_str)

        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        block_size = int(cfg["block_size"])
        batch_size = int(cfg["batch_size"])
        model = CharTransformer(
            vocab_size=len(chars),
            d_model=int(mdl["d_model"]),
            n_layer=int(mdl["n_layer"]),
            n_head=int(mdl["n_head"]),
            block_size=block_size,
            dropout=float(mdl["dropout"]),
        ).to(device)

        groups = model.layer_groups()
        group_names = [g[0] for g in groups]
        total_params = sum(p.numel() for p in model.parameters())

        # 独立采样随机数生成器：保证同种子的不同实验每一步抽到完全相同的训练批次
        train_gen = torch.Generator(device="cpu").manual_seed(seed + 10007)
        val_gen = torch.Generator(device="cpu").manual_seed(seed + 20011)

        def get_batch(source_data: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
            max_start = max(1, len(source_data) - block_size - 1)
            ix = torch.randint(0, max_start, (batch_size,), generator=gen)
            x = torch.stack([source_data[i : i + block_size] for i in ix]).to(device)
            y = torch.stack([source_data[i + 1 : i + block_size + 1] for i in ix]).to(device)
            return x, y

        @torch.no_grad()
        def eval_val_and_sample() -> tuple[float, str]:
            model.eval()
            val_gen.manual_seed(seed + 20011)
            losses = []
            for _ in range(8):
                vx, vy = get_batch(val_data, val_gen)
                _, vloss = model(vx, vy)
                losses.append(float(vloss.item()))
            mean_val = sum(losses) / len(losses)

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

        def layer_weight_stats() -> dict[str, dict[str, float]]:
            stats: dict[str, dict[str, float]] = {}
            with torch.no_grad():
                for name, params in groups:
                    flat = torch.cat([p.detach().float().view(-1) for p in params])
                    stats[name] = {
                        "mean": round(float(flat.mean().item()), 6),
                        "std": round(float(flat.std().item()), 6),
                        "l2": round(float(torch.linalg.vector_norm(flat).item()), 4),
                        "max_abs": round(float(flat.abs().max().item()), 5),
                    }
            return stats

        def save_snapshot(tag: str, step_num: int, loss_val: float | None, val_loss_val: float | None) -> None:
            rel = f"artifacts/snap_{tag}.pt"
            lstats = layer_weight_stats()
            torch.save(
                {
                    "tag": tag,
                    "step": step_num,
                    "loss": loss_val,
                    "val_loss": val_loss_val,
                    "layer_stats": lstats,
                    "state_dict": {k: v.detach().cpu().half() for k, v in model.state_dict().items()},
                },
                run_dir / rel,
            )
            w.event({
                "type": "snapshot",
                "step": step_num,
                "t": round(time.perf_counter() - t0, 3),
                "tag": tag,
                "file": rel,
                "loss": loss_val,
                "val_loss": val_loss_val,
                "layer_stats": lstats,
            })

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
        log_every = int(cap["log_every"])
        val_every = int(cap["val_every"])
        param_every = int(cap["param_every"])
        grad_clip = float(cfg.get("grad_clip") or 0.0)
        fault_inject = cfg.get("fault_inject")

        w.event({
            "type": "start",
            "t": 0.0,
            "params": total_params,
            "total_steps": steps,
            "layer_groups": group_names,
            "device": str(device),
            "vocab_size": len(chars),
        })

        init_val_loss, init_sample = eval_val_and_sample()
        w.event({
            "type": "val",
            "step": 0,
            "t": round(time.perf_counter() - t0, 3),
            "val_loss": round(init_val_loss, 5),
            "sample": init_sample,
        })
        save_snapshot("init", 0, round(init_val_loss, 5), round(init_val_loss, 5))
        best_val = init_val_loss
        diverged_saved = False

        for step in range(1, steps + 1):
            if (run_dir / "cancel.flag").exists():
                w.event({"type": "error", "t": round(time.perf_counter() - t0, 3), "message": f"用户在第 {step} 步取消"})
                w.status("cancelled", last_step=step)
                w.close()
                return 0

            if fault_inject == "crash_midway" and step == max(2, steps // 2):
                raise RuntimeError(f"故障演练：在第 {step} 步模拟运行中断")

            xb, yb = get_batch(train_data, train_gen)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(xb, yb)
            loss_val = float(loss.item())

            if math.isnan(loss_val) or math.isinf(loss_val):
                save_snapshot("diverged", step, None, None)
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
                save_snapshot("diverged", step, round(loss_val, 5), None)
                msg = f"第 {step} 步梯度出现 NaN/Inf，训练发散并已自动停止（前 {step - 1} 步数据完整保留）"
                w.event({"type": "error", "step": step, "t": round(time.perf_counter() - t0, 3), "message": msg})
                w.status("failed", error=msg, last_step=step)
                w.close()
                return 1

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            if not diverged_saved and loss_val > max(init_val_loss * 3.0, 12.0):
                save_snapshot("diverged", step, round(loss_val, 5), None)
                diverged_saved = True

            if step == 1 or step % log_every == 0 or step == steps:
                w.event({
                    "type": "step",
                    "step": step,
                    "t": round(time.perf_counter() - t0, 3),
                    "loss": round(loss_val, 5),
                    "grad_norm": round(total_grad, 5),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "layers": layer_grads,
                })
            else:
                w.beat()

            if step % param_every == 0 or step == steps:
                with torch.no_grad():
                    cur_flat = {
                        name: torch.cat([p.detach().float().view(-1) for p in params])
                        for name, params in groups
                    }
                    step_sq = 0.0
                    init_sq = 0.0
                    layer_dists: dict[str, float] = {}
                    for name in group_names:
                        d_prev = float(torch.linalg.vector_norm(cur_flat[name] - prev_flat[name]).item())
                        d_init = float(torch.linalg.vector_norm(cur_flat[name] - init_flat[name]).item())
                        step_sq += d_prev * d_prev
                        init_sq += d_init * d_init
                        layer_dists[name] = round(d_init, 5)
                    prev_flat = cur_flat
                w.event({
                    "type": "param",
                    "step": step,
                    "t": round(time.perf_counter() - t0, 3),
                    "update_norm": round(math.sqrt(step_sq), 5),
                    "dist_from_init": round(math.sqrt(init_sq), 5),
                    "layers": layer_dists,
                })

            if step % val_every == 0 or step == steps:
                vloss, sample_txt = eval_val_and_sample()
                w.event({
                    "type": "val",
                    "step": step,
                    "t": round(time.perf_counter() - t0, 3),
                    "val_loss": round(vloss, 5),
                    "sample": sample_txt,
                })
                if vloss < best_val:
                    best_val = vloss
                    save_snapshot("best", step, round(loss_val, 5), round(vloss, 5))

        save_snapshot("final", steps, round(loss_val, 5), round(best_val, 5))
        w.status("done", last_step=steps)
        w.close()
        return 0
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        w.event({"type": "error", "t": round(time.perf_counter() - t0, 3), "message": msg})
        w.status("failed", error=msg)
        w.close()
        return 1


if __name__ == "__main__":
    sys.exit(_run_subprocess(Path(sys.argv[1])))
