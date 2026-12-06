#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
recommend.py — 推理参数推荐引擎（llama-shell macOS 版）

移植自 toshllm 0.87.11 的规划启发式（Engelbert Delgado），针对
本地硬件（i5-12400F / 32GB / macOS x64 + llama.cpp b12212）裁剪。

公式（与 toshllm 一致，保留原常数）：
  computeGB = 0.9 + paramsB * 0.012
  dense 全 GPU：need = weights*1.03 + kv + compute
  MoE：denseGB(attention+shared) 常驻 GPU；experts 按 VRAM 余量切分；
       ncmoe = ceil(layers * cpu_experts/experts)
  KV 精确值 = attn_layers * heads_kv * (klen+vlen) * 2 字节/token（f16）
  kvTypeScale: f16=1.0 q8_0=0.53 q5_1=0.38 q5_0=0.36 q4_1=0.32 其它≈0.30
  RAM 带宽按 48 GB/s；MoE 效率 0.48
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field

GiB = 1024 ** 3

# 项目根目录（兼容开发环境与打包后 .app 内运行）
BASE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- 硬件探测

@dataclass
class Hardware:
    ram_gb: float
    physical_cores: int
    logical_cores: int
    cpu_brand: str
    gpus: list = field(default_factory=list)   # [{name, vram_gb, integrated}]
    ram_bw_gbps: float = 48.0                  # toshllm 常数
    metal_compute: bool = True                 # 是否有 Metal 可算 GPU
    vulkan_compute: bool = False               # 若走 Vulkan 后端，独显即可用作计算

    @property
    def best_gpu(self):
        dis = [g for g in self.gpus if not g.get("integrated")]
        return (dis or self.gpus or [None])[0]

    @property
    def vram_gb(self) -> float:
        return (self.best_gpu or {}).get("vram_gb", 0.0) or 0.0

    @property
    def has_gpu(self) -> bool:
        """可 offload 的 GPU：须真有 VRAM 且 Metal 可算（显示-only 不算）。"""
        g = self.best_gpu
        if not g or g.get("vram_gb", 0) <= 0.2:
            return False
        if not g.get("usable_compute", self.metal_compute):
            return False
        return True

    @property
    def bw_vram(self) -> float:
        """独显显存带宽（GB/s），按 GPU 型号识别；未知回退 384（RX 6600 量级）。
        用于 full_gpu/MoE 速度估算——8G 时代写死 384，16G RX 6800 XT 实为 512。"""
        return (self.best_gpu or {}).get("bw_gbps", 384.0) or 384.0


def _gpu_bw_gbps(name: str) -> float:
    """按 GPU 型号识别显存带宽（GB/s）。更具体（带 xt/xtx）的型号优先匹配。
    未知/异常 → 384（保守取 RX 6600 量级，宁低估不冒 OOM）。"""
    n = name.lower()
    table = [
        # AMD（本机 12-03 升级 RX 6800 XT 16G；跨机移植亦覆盖常见 AMD/N 卡）
        ("9070 xtx", 960), ("9070 xt", 960), ("9060 xt", 512), ("9050", 320),
        ("7900 xtx", 960), ("7900 xt", 800), ("7900 gre", 512), ("7900", 576),
        ("7800 xtx", 960), ("7800 xt", 960), ("7800", 960),
        ("7700 sxt", 960), ("7600 xt", 320), ("7600", 320),
        ("6950 xt", 512), ("6900 xt", 512), ("6800 xt", 512), ("6800", 448),
        ("6700 xt", 320), ("6600 xt", 320), ("6600", 384), ("6500 xt", 224),
        # NVIDIA
        ("rtx 5090", 1792), ("rtx 5080", 960), ("rtx 5070 ti", 816),
        ("rtx 5070", 512), ("rtx 5060", 384), ("rtx 4090", 1008),
        ("rtx 4080", 717), ("rtx 4070 ti", 504), ("rtx 4070", 320),
        ("rtx 4060", 272), ("rtx 3090", 936), ("rtx 3080", 760),
        ("rtx 3070", 448), ("rtx 3060", 336),
        # Intel Arc
        ("b58", 512), ("a770", 512), ("a750", 512), ("a580", 512), ("a380", 256),
        # Apple 集成（共享内存带宽，M 系差异大）
        ("m4 max", 546), ("m4 pro", 273), ("m4", 120), ("m3 max", 400),
        ("m3 pro", 153), ("m3", 100), ("m2 ultra", 800), ("m2 pro", 200),
        ("m2 max", 400), ("m2", 100), ("m1 ultra", 800), ("m1 pro", 200),
        ("m1 max", 400), ("m1", 68),
    ]
    for key, bw in table:
        if key in n:
            return float(bw)
    return 384.0


def detect_hardware(ram_bw_override: float | None = None) -> Hardware:
    def sysctl(name: str):
        try:
            out = subprocess.run(["sysctl", "-n", name],
                                 capture_output=True, text=True, timeout=5)
            return out.stdout.strip()
        except Exception:
            return ""
    ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                             capture_output=True, text=True).stdout or "0") / GiB
    pc = int(sysctl("hw.physicalcpu") or "0")
    lc = int(sysctl("hw.ncpu") or "0")
    brand = sysctl("machdep.cpu.brand_string")
    gpus: list[dict] = []
    try:
        prof = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"],
                              capture_output=True, text=True, timeout=20).stdout
        data = json.loads(prof)
        for item in data.get("SPDisplaysDataType", []):
            name = item.get("_name") or item.get("sppci_model") or "?"
            mem = item.get("spdisplays_vram") or item.get("spdisplays_wired")
            vram = 0.0
            m = re.search(r"([\d.]+)\s*([GM])B", str(mem)) if mem else None
            if m:
                vram = float(m.group(1)) if m.group(2) == "G" else float(m.group(1)) / 1024.0
            low = name.lower()
            integrated = any(k in low for k in ("integrated", "uhd", "iris", "vga"))
            gpus.append({"name": name, "vram_gb": round(vram, 1),
                         "integrated": integrated, "bw_gbps": _gpu_bw_gbps(name)})
    except Exception:
        pass
    for g in gpus:
        if g["integrated"]:
            g["vram_gb"] = min(g["vram_gb"], 0.5)   # iGPU 视为不可用预算
    hw = Hardware(ram_gb=ram, physical_cores=pc, logical_cores=lc,
                  cpu_brand=brand, gpus=gpus,
                  ram_bw_gbps=ram_bw_override or 48.0)
    hw.metal_compute = _metal_compute_available()
    for g in gpus:
        if g.get("integrated"):
            g["usable_compute"] = hw.metal_compute
        else:
            g["usable_compute"] = True
    hw.vulkan_compute = any((not g.get("integrated")) and g.get("vram_gb", 0) > 0.2
                            for g in gpus)
    return hw


def _metal_compute_available() -> bool:
    """本机是否存在 llama.cpp Metal 可识别的计算 GPU（非仅显示）。
    AMD 独显在 macOS 上走 Metal 3 驱动（非 Vulkan），系统级 Metal 支持即可。
    """
    # 方法 1：SPMetalDataType（Apple Silicon 或较新 Intel）
    try:
        out = subprocess.run(
            ["system_profiler", "SPMetalDataType"],
            capture_output=True, text=True, timeout=20).stdout
        if "Metal Devices" in out or ("GPU" in out and "VRAM" in out):
            return True
    except Exception:
        pass

    # 方法 2：SPDisplaysDataType 查 Metal Support 字段（AMD/NVIDIA 独显走 Metal 3）
    try:
        out = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"],
            capture_output=True, text=True, timeout=20).stdout
        if "Metal Support" in out and "Metal" in out:
            return True
    except Exception:
        pass

    return False


# ---------------------------------------------------------------- 模型参数解析

def _parse_size(name: str) -> tuple[float, float]:
    """从模型名解析 (总参数B, 激活参数B)。'A<N>B' 为 MoE 激活参数量。"""
    name = name.upper()
    active = 0.0
    am = re.search(r"A(\d+(?:\.\d+)?)\s?B", name)
    if am:
        active = float(am.group(1))
    tot = 0.0
    for mm in re.finditer(r"(\d+(?:\.\d+)?)\s?B", name):
        tot = max(tot, float(mm.group(1)))
    if active and not tot:
        tot = active
    return tot, active


# 量化 bytes/param（近似，用于由文件大小反推参数量）
QUANT_BYTES = {
    1: 2.0, 2: 0.56, 3: 0.56, 7: 1.06, 13: 0.44, 14: 0.55, 15: 0.57,
    16: 0.67, 17: 0.69, 18: 0.81, 31: 0.53, 32: 2.0, 38: 0.50, 39: 0.56,
    42: 1.0,
    # 2026 新量化（Bonsai 实测：PQ2_0=85B/320、PTQ1_0=70B/320，11-27）
    141: 0.27, 143: 0.22,
}


def model_stats(h) -> dict:
    """把 gguf_fast.ModelHeader 归纳成推荐引擎需要的量。"""
    # file_gb = 磁盘实际大小（加载占用量）。不再用 tensor_bytes——新量化类型
    # （如 PQ2_0/PTQ1_0）曾致 tensor walk 漏算（Bonsai 6.98G 被算成 0.32G，11-27 修复）
    file_gb = h.size_gb
    # tensor walk 漏算（unknown 量化计 0 字节）时，按磁盘/已算比例放大 expert/other，保住切分比
    scale = 1.0
    if h.tensor_bytes > 0 and h.tensor_bytes < 0.9 * file_gb * GiB:
        scale = file_gb * GiB / h.tensor_bytes
    expert_gb = h.expert_bytes * scale / GiB
    layers = h.layers or 0
    is_moe = (h.expert_tensor_count > 0) or (h.expert_count > 0)
    raw_name = h.model_name or ""
    fallback = h.path.rsplit("/", 1)[-1] if getattr(h, "path", "") else "?"
    stem = fallback.rsplit(".", 1)[0]
    # 转换管线偶发把占位模板名写进 GGUF general.name（如 "Staged_Tmpl"）：
    # 头部名不含数字而文件名含 → 改用文件名 stem（B 数解析与显示随之修正）
    if raw_name and not any(c.isdigit() for c in raw_name) and any(c.isdigit() for c in stem):
        raw_name = stem
    name = raw_name or fallback
    tot, act = _parse_size(name)
    if not tot and file_gb > 0:
        bpp = QUANT_BYTES.get(h.file_type, 0.57)
        tot = file_gb * GiB / bpp / 1e9
    if is_moe and not act:
        act = tot * 0.11
    kv_bpt = getattr(h, "kv_bytes_per_token_f16", 0)
    ssm_state_gb = getattr(h, "ssm_state_bytes", 0) / GiB
    other_gb = h.other_bytes * scale / GiB
    return {"name": name, "path": getattr(h, "path", ""), "file_gb": file_gb,
            "expert_gb": expert_gb, "other_gb": other_gb,
            "arch": getattr(h, "arch", "") or h.kv_vals.get("_arch_guess", ""),
            "ple_gb": round(getattr(h, "ple_bytes", 0) * scale / GiB, 3),
            "layers": layers, "is_moe": is_moe,
            "total_b": tot, "active_b": act, "kv_bpt": kv_bpt,
            "ssm_state_gb": ssm_state_gb,
            "kv_layers": getattr(h, "kv_layers", 0),
            "ssm_layers": getattr(h, "ssm_layers", 0),
            "expert_count": getattr(h, "expert_count", 0),
            "active_experts": getattr(h, "active_experts", 0),
            "mtp_layers": getattr(h, "mtp_layers", 0)}


# ---------------------------------------------------------------- 参数估算

KV_TYPE_SCALE = {"f16": 1.0, "q8_0": 0.53, "q5_1": 0.38, "q5_0": 0.36,
                 "q4_1": 0.32, "q4_0": 0.30, "iq4_nl": 0.30, "turbo4": 0.25}


def _kv_gb(st: dict, ctx: int, kv_type_k: str, kv_type_v: str | None = None) -> float:
    """KV 缓存估算（双侧：K 与 V 取重侧，Unsloth _vram_fit 思路，12-03 借鉴）。
    kv_type_v 缺省则等于 kv_type_k（兼容旧单键）。"""
    vk = kv_type_v or kv_type_k
    kv_bpt = st.get("kv_bpt")
    total_b = st.get("total_b", 0)
    if kv_bpt:
        base = kv_bpt * ctx / GiB
    else:
        per_k = 0.10 if total_b >= 25 else 0.08 if total_b >= 12 else 0.05
        base = per_k * ctx / 1024
    scale = max(KV_TYPE_SCALE.get(kv_type_k, 0.30), KV_TYPE_SCALE.get(vk, 0.30))
    return base * scale


def _kv_gb_single(st: dict, ctx: int, kv_type: str) -> float:
    """兼容旧单键（prefill 等仍可用）。"""
    return _kv_gb(st, ctx, kv_type, kv_type)


def estimate(st: dict, ctx: int, kv_type: str, hw: Hardware,
             ncmoe_override: int | None = None,
             kv_type_v: str | None = None,
             vram_reserve_gb: float = 1.0) -> dict:
    file_gb, expert_gb = st["file_gb"], st["expert_gb"]
    layers, is_moe, total_b, active_b = st["layers"], st["is_moe"], st["total_b"], st["active_b"]
    kv_bpt = st["kv_bpt"]
    # PLE n-gram 表（qwen4exp eng，per_layer_token_embd）：可 lazy 留 NVMe，
    # 不进 RAM/VRAM 预算（12-05 社区口径 + 本机 RSS 实测：lazy 时 PLE 不驻留）
    ple_gb = float(st.get("ple_gb", 0.0) or 0.0)
    file_gb_eff = max(0.3, file_gb - ple_gb)   # 常驻预算只算「表以外」的权重

    vram_budget = max(0.0, hw.vram_gb - vram_reserve_gb)
    bw_vram = hw.bw_vram if hw.has_gpu else hw.ram_bw_gbps   # 有显存按型号识别的真实独显带宽

    vk = kv_type_v or kv_type
    kv_gb = _kv_gb(st, ctx, kv_type, vk)
    compute_gb = 0.9 + total_b * 0.012

    out: dict = {"ctx": ctx, "kv_type": kv_type, "kv_type_v": vk, "kv_gb": round(kv_gb, 2),
                 "vram_budget_gb": round(vram_budget, 2), "warnings": []}

    if not is_moe:
        need = file_gb_eff * 1.03 + kv_gb + compute_gb
        if hw.has_gpu and need <= vram_budget:
            out.update(mode="full_gpu", n_gpu_layers=layers, n_cpu_moe=0,
                       vram_need_gb=round(need, 2), ram_need_gb=0.7, level="ideal",
                       speed=f"~{max(4, int(bw_vram / max(0.5, file_gb_eff)))} t/s")
            return out
        if hw.has_gpu and file_gb_eff * 0.5 <= vram_budget and file_gb_eff < hw.ram_gb * 0.6:
            # MTP 内嵌头预留：vanilla/tosh 的 MTP 头需驻显存（≈1 层 + 0.1g，与 mtp_headroom 同口径），
            # 不预留则 ngl 算多 → 加载时显存被 MTP 头挤爆，引擎自动缩水或 OOM
            mtp_reserve = 0.0
            if st.get("mtp_layers", 0) > 0:
                mtp_reserve = file_gb / max(1, layers) + 0.1
            # Metal 工作集余量（12-03 27B@16G 实测边界：44 层 OK / 50 层 VRAM 顶格卡死，
            # 模型公式 weights+KV+compute+MTP 之外还需 ~1.5G 缓冲：FA 工作区/draft KV/Metal context）
            on_gpu = max(0.0, vram_budget - kv_gb - compute_gb - mtp_reserve - 1.5)
            # 分段带宽模型：显存侧 on_gpu/bw_vram + RAM 侧剩余/ram_bw（12-03 修正：
            # 旧式 file_gb*((…)/bw)/GiB 单位错乱，16G 卡上打出 ~10000 t/s 荒谬值）
            on_gpu_gb = min(file_gb_eff, on_gpu)
            per_tok_s = on_gpu_gb / bw_vram + (file_gb_eff - on_gpu_gb) / hw.ram_bw_gbps
            # 具体层数（12-03 主人定规「着重优化 dense 半上卡」）：按 VRAM 预算实算，
            # 不再让 prefill 盲取 layers//2（16G 卡上 27B Q4 只能上 1/3 层，白丢 5G 显存）
            per_layer_gb = file_gb_eff / max(1, layers)
            ngl_partial = max(0, min(layers, int(on_gpu_gb / max(1e-3, per_layer_gb)) - 1))  # -1 层留余量
            out.update(mode="cpu_partial", n_gpu_layers=-1, ngl_partial=ngl_partial,
                       n_cpu_moe=0,
                       vram_need_gb=round(min(vram_budget, on_gpu + kv_gb + compute_gb + mtp_reserve), 2),
                       ram_need_gb=round(file_gb_eff - on_gpu + 2, 1),
                       level="slow",
                       speed=f"~{max(4, int(1 / max(1e-4, per_tok_s)))} t/s 理论上限（GPU {ngl_partial}/{layers} 层+CPU）")
            if st.get("mtp_layers", 0) > 0:
                out.setdefault("hints", []).append(
                    f"模型含内嵌 MTP 头（mtp_layers={st.get('mtp_layers')}：spec_type=mtp"
                    f"（vanilla 引擎为 draft-mtp）实测可提速 ~+50% 生成速度")
            return out
        if hw.has_gpu:
            out.update(mode="reject_gpu", n_gpu_layers=0, n_cpu_moe=0,
                       vram_need_gb=round(need, 2), level="no",
                       speed="纯 CPU 运行")
            out["hints"] = [
                "dense 模型超显存：可手动试 attention/GPU + FFN/CPU 切分，",
                "如 --n-cpu-ffn 40（配合 -ngl 调高，面板「n-cpu-ffn」项）"]
            out["warnings"].append(f"GPU 余量 {vram_budget:.1f} GiB 不够，转纯 CPU")
            return out
        ram_need = file_gb + 1.5
        if ram_need > hw.ram_gb * 0.72:
            out.update(mode="reject", level="no",
                       warnings=out["warnings"] + [f"需 ~{ram_need:.1f} GiB RAM（>72% 的 {hw.ram_gb:.0f} GiB）"])
            return out
        out.update(mode="cpu_only", n_gpu_layers=0, n_cpu_moe=0,
                   vram_need_gb=0, ram_need_gb=round(ram_need, 1), level="slow",
                   speed=f"~{max(4, int(hw.ram_bw_gbps / max(0.5, file_gb)))} t/s (CPU 主导)")
        return out

    # ---- MoE：attention/shared 常驻，experts 按余量切分（PLE 表除外，留 NVMe）
    dense_gb = max(0.3, file_gb_eff - expert_gb) if expert_gb > 0 else 1.3
    ssm_state_gb = st.get("ssm_state_gb", 0.0)
    overhead_gb = dense_gb + 0.1 + kv_gb + compute_gb + ssm_state_gb
    experts = expert_gb if expert_gb > 0 else max(0.0, file_gb_eff - 1.3)
    gpu_exp = min(experts, max(0.0, vram_budget - overhead_gb)) if hw.has_gpu else 0.0
    cpu_exp = experts - gpu_exp
    ram_need = file_gb_eff + kv_gb + 1.0   # 常驻=表外权重+KV；PLE 走 NVMe lazy 不计

    if hw.has_gpu:
        if ram_need > hw.ram_gb * 0.72:
            out.update(mode="reject", level="no",
                       warnings=out["warnings"] + [f"需 ~{ram_need:.1f} GiB 主机内存（>72%）"])
            return out
        auto_ncmoe = min(layers, int(layers * (cpu_exp / experts) + 0.5)) if experts else 0
        warns = list(out["warnings"])
        if ncmoe_override is not None:
            ncmoe = max(0, min(layers, ncmoe_override))
        else:
            ncmoe = auto_ncmoe
            while ncmoe < layers and (overhead_gb + experts * (1 - ncmoe / max(1, layers))) > vram_budget + 1e-6:
                ncmoe += 1
        frac = min(1.0, ncmoe / max(1, layers))
        c_exp = experts * frac
        g_exp = experts - c_exp
        vram_need_now = overhead_gb + g_exp
        if ncmoe_override is not None and vram_need_now > vram_budget + 1e-6:
            warns.append(f"强制 {ncmoe} 层进 CPU：vram_need {vram_need_now:.2f}g 超预算 {vram_budget:.1f}g，可能 OOM/换页")
        # bps 用「表外权重」口径：PLE n-gram 表不是按参数量随每步读的权重流，
        # 计入 bps 会把 active 读取量高估 1.7x（35B：33.5G/35B=0.96 vs 表外 0.52）
        bps = file_gb_eff / max(1.0, total_b)
        act_gb = active_b * bps
        per_tok = act_gb * ((1 - frac) / bw_vram + frac / hw.ram_bw_gbps) / GiB
        tg = 0.48 / max(1e-4, per_tok)
        tg = min(max(60.0, bw_vram / 4), max(4.0, tg))   # 速度上限按真实带宽缩放（8G 时代写死 384/4=96）
        lvl = "slow" if frac > 0.85 else "good"
        if vram_need_now > vram_budget + 1e-6:
            lvl = "warn"
        if ncmoe > 30:
            warns.append(f"{ncmoe} 层专家在 CPU：prefill 收益低于成本，pp 会明显变慢")
        hints = []
        free_gb = vram_budget - vram_need_now
        if ncmoe > 0 and free_gb >= 0.5:
            hints.append(
                f"experts 在 CPU 且 VRAM 余 ~{free_gb:.1f}g：vanilla 可加 "
                f"--moe-cache-mib ≤{max(256, int(free_gb * 1024))}（热专家上 GPU，提速但吃显存）")
        elif ncmoe > 0:
            hints.append("VRAM 已满，勿再加 --moe-cache-mib（会挤爆显存）")
        # 11-13 定规：不再自动注入 --n-cpu-moe；全专家上显存的 OOM 风险降级为提示
        # （GUI info 红字），用户需要时把建议值复制进自定义参数框
        full_gpu_gb = overhead_gb + g_exp + c_exp
        oom_risk = ncmoe > 0 and full_gpu_gb > vram_budget + 1e-6
        if oom_risk:
            hints.append(
                f"⚠️ OOM 风险：模型+全部专家 ~{full_gpu_gb:.1f}g 装不下 {vram_budget:.0f}g 显存，"
                f"-ngl 999 不配 --n-cpu-moe 会加载失败；建议复制进自定义参数框：--n-cpu-moe {ncmoe}")
            # AMD 事故预案（ToshLLM 本机 8G 调优经验，12-03 借鉴）
            hints.append(
                "AMD GPU 大 MoE 已知事故：引擎停止响应/Metal OOM → 提高 --n-cpu-moe 把更多专家放 CPU；"
                "tosh 引擎报 'refused a single oversized memory block' → 命令前加 env TOSH_METAL_MAX_BUFFER_MB=1024")
        # mlock 提示（ToshLLM："enable --mlock so the model never falls into swap"）：
        # 专家在 CPU 且主机内存有余量 → 建议 --mlock 防换页
        if ncmoe > 0 and c_exp > 1.0 and ram_need <= hw.ram_gb * 0.72 * 0.9:
            hints.append(f"主机内存有余量（~{ram_need:.1f}g/{hw.ram_gb:.0f}g）：可加 --mlock 防专家落 swap（复制进自定义参数框）")
        # MoE ubatch 推荐（ToshLLM pick_ub 逻辑，12-03 借鉴）：
        # 512(默认) / 1024(需 ctx≤32768) / 2048(需 ctx≤32768 且 active_ratio>1/16)
        # 每 512 tokens ≈ 0.5GB VRAM；CPU 专家时大 batch 摊销上传开销
        active_ratio = active_b / max(1.0, total_b)
        free_vram = max(0.0, vram_budget - vram_need_now)
        if free_vram >= 1.0 and ctx <= 32768 and active_ratio > 1.0 / 16:
            ubatch_rec = 2048
        elif free_vram >= 0.5 and ctx <= 32768:
            ubatch_rec = 1024
        else:
            ubatch_rec = 512
        # 热专家缓存推荐 MiB
        moe_cache_rec = max(256, int(free_gb * 1024)) if ncmoe > 0 and free_gb >= 0.5 else 0
        out.update(mode="moe_split", n_gpu_layers=-1, n_cpu_moe=ncmoe, oom_risk=oom_risk,
                   vram_need_gb=round(overhead_gb + g_exp, 2),
                   ram_need_gb=round(ram_need, 1), level=lvl,
                   speed=f"~{max(4, int(tg * 0.8))}-{int(tg)} t/s",
                   gpu_experts_gb=round(g_exp, 1), cpu_experts_gb=round(c_exp, 1),
                   hints=hints, warnings=warns,
                   n_cmoe_recommended=ncmoe,
                   ubatch_recommended=ubatch_rec,
                   moe_cache_mib_recommended=moe_cache_rec)
        return out

    # 无 GPU 的 MoE：experts 全走 CPU
    if ram_need > hw.ram_gb * 0.72:
        out.update(mode="reject", level="no",
                   warnings=out["warnings"] + [f"需 ~{ram_need:.1f} GiB 主机内存（>72% 的 {hw.ram_gb:.0f}）"])
        return out
    act_gb = active_b * (file_gb_eff / max(1.0, total_b))
    hints = []
    if ple_gb > 1.0:
        hints.append(
            f"PLE n-gram 表 {ple_gb:.1f}G（per_layer_token_embd）留 NVMe：命令须带 "
            f"--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU"
            f"（vanilla 官方构建自动注入；表不占 RAM，32G 机器也装得下）")
    _q4 = st.get("arch") == "qwen4exp"
    _speed_note = ""
    if _q4:
        hints.append("qwen4exp：必带 -np 1 + --ctx-checkpoints 0（上游 per-step checkpoint 与多 slot 已知问题）。"
                     "MTP 默认关：本机 65K ctx 实测开 MTP 反而更慢（7.3 vs 无 MTP ~10 t/s，接受率 0.75，12-05 主人复测 Windows 亦同）；"
                     "短 ctx 手动试再开（n-max 1 最优工况）")
        _speed_note = "；qwen4exp 本机 65K 实测：无 MTP ~10 t/s，开 MTP 反而 ~7.3（默认关）"
    out.update(mode="cpu_only", n_gpu_layers=0, n_cpu_moe=0,
               vram_need_gb=0, ram_need_gb=round(ram_need, 1), level="slow",
               speed=f"~{max(4, int(hw.ram_bw_gbps / max(0.5, act_gb)))} t/s (CPU，active 参数；含 MoE 散射/PLE 随机读实际更低){_speed_note}",
               hints=hints)
    return out


# ---------------------------------------------------------------- 上下文推荐

def recommend(st: dict, hw: Hardware, ctx: int | None = None,
              kv_type: str | None = None, kv_type_v: str | None = None,
              ncmoe: int | None = None,
              binary: str | None = None) -> dict:
    """主入口：自动选 ctx/KV，输出完整推荐。st = model_stats(h)。
    kv_type = K 侧量化；kv_type_v = V 侧量化（缺省等于 K 侧）。
    binary = 引擎二进制（可选）：纯 CPU 引擎（vanilla 预编译/ik）按无 GPU 口径规划，
    避免在 16G 显存机器上给出 CPU 引擎根本用不上的 MoE GPU 切分（12-05 Qwen4 定规）。"""
    if binary and not engine_has_gpu_backend(binary):
        hw = no_gpu_hw(hw)
    ctx = ctx or 16384
    kv = kv_type or "q8_0"
    vk = kv_type_v or kv
    trial = estimate(st, ctx, kv, hw, ncmoe_override=ncmoe, kv_type_v=vk)
    if trial.get("vram_need_gb", 0) > trial.get("vram_budget_gb", 1e9) * 0.98 and kv == "f16":
        trial2 = estimate(st, ctx, "q8_0", hw, ncmoe_override=ncmoe, kv_type_v="q8_0")
        if trial2.get("ram_need_gb", 0) <= trial.get("ram_need_gb", 1e9) + 2:
            trial = trial2
            trial["warnings"] = ["KV 降为 q8_0 以保证内存余量（精度损失很小）"] + list(trial2.get("warnings", []))
    trial["model"] = st["name"]
    return trial


# 各参数 key -> flag 映射（flag 名与取值均已从 b12212 两个二进制的 --help 实测确认）
# 值为 None = 省略该 flag（保持二进制默认）
# "default" / "" / "不配置" 在 build_command 统一跳过
FLAG_MAP = {
    # CPU / MoE
    "threads": lambda v: ["--threads", str(v)] if str(v).strip() not in ("", "auto", "default", "不配置") else None,
    "cpu_moe": lambda v: ["--cpu-moe"] if str(v).strip() == "on" else None,
    # -ncmoe 数字面板项：显式指定 N 时下发 --n-cpu-moe N；default/auto/0/空 不下发（二进制自身默认 auto）
    "ncpu_moe": lambda v: ["--n-cpu-moe", str(v)] if str(v).strip() not in ("", "0", "auto", "default", "不配置") else None,
    "moe_cache_mib": lambda v: ["--moe-cache-mib", str(v)] if str(v).strip() not in ("0", "", "default", "不配置") else None,
    "moe_cache_cpu_share": lambda v: ["--moe-cache-cpu-share", str(v)] if str(v).strip() not in ("0", "0.0", "", "default", "不配置") else None,
    # 直传型数值参数：选 "default"/"不配置"/空 时同样必须省略 flag（llama-server 用自身默认值），
    # 否则命令行出现字面 "default"（如 --ctx-size default），arg 解析直接失败→启动失败（11-13 主人报告）
    "batch": lambda v: ["-b", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "ubatch": lambda v: ["--ubatch-size", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "no_warmup": lambda v: ["--no-warmup"] if str(v).strip() == "on" else None,
    "dynamic_moe": lambda v: ["--dynamic-moe", "on"] if str(v).strip() == "on" else None,
    # 上下文 / KV / FA / load
    "ctx": lambda v: ["--ctx-size", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "flash_attn": lambda v: ["--flash-attn", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    # K/V 分开设（b12212 实测 -ctk/-ctv）；GUI 旧键 cache_type 由 GUI 层迁移到 k/v
    "cache_type_k": lambda v: ["--cache-type-k", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "cache_type_v": lambda v: ["--cache-type-v", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    # MTP（Multi-Token Prediction）投机解码，b12212 vanilla 实测支持
    "spec_type": lambda v: ["--spec-type", str(v)] if str(v).strip() not in ("", "off", "none", "default", "auto", "不配置") else None,
    "spec_draft_model": lambda v: ["--spec-draft-model", str(v)] if str(v).strip() not in ("", "off", "auto", "default", "不配置") else None,
    # --lora 适配器（文本主模型 LoRA，如 inkling2-mini）；仅 vanilla 引擎可用，非 vanilla 在 build_command 剥掉
    "lora": lambda v: ["--lora", str(v)] if str(v).strip() not in ("", "off", "auto", "default", "不配置") else None,
    "spec_draft_n_max": lambda v: ["--spec-draft-n-max", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "spec_ngram_mod_n_match": lambda v: ["--spec-ngram-mod-n-match", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "spec_ngram_mod_n_min": lambda v: ["--spec-ngram-mod-n-min", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "spec_ngram_mod_n_max": lambda v: ["--spec-ngram-mod-n-max", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "spec_draft_cache_type_k": lambda v: ["--cache-type-k-draft", str(v)] if str(v).strip() not in ("", "auto", "default", "不配置") else None,
    "spec_draft_cache_type_v": lambda v: ["--cache-type-v-draft", str(v)] if str(v).strip() not in ("", "auto", "default", "不配置") else None,
    "cache_reuse": lambda v: ["--cache-reuse", str(v)] if str(v).strip() not in ("0", "", "default", "不配置") else None,
    # cache-ram：KV 缓存 RAM 上限（MiB，1k 分档）；default/0=省略（二进制默认 8192）
    "cache_ram": lambda v: ["--cache-ram", str(v)] if str(v).strip() not in ("", "0", "default", "不配置") else None,
    "swa_full": lambda v: ["--swa-full"] if str(v).strip() == "on" else None,
    "load_mode": lambda v: ["--load-mode", str(v)] if str(v).strip() not in ("", "auto", "default", "不配置") else None,
    # 多模态 / 视觉塔（mmproj）
    "mmproj": lambda v: ["--mmproj", str(v)] if str(v).strip() not in ("", "off", "auto", "default", "不配置") else None,
    "mmproj_device": lambda v: ["--mmproj-device", str(v)] if str(v).strip() not in ("none", "auto", "", "default", "不配置") else None,
    "image_min_tokens": lambda v: ["--image-min-tokens", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "image_max_tokens": lambda v: ["--image-max-tokens", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    # agent / jinja
    "agent": lambda v: ["--agent"] if str(v).strip() == "on" else None,
    "jinja": lambda v: ["--jinja"] if str(v).strip() == "on" else None,
    # 采样 / 惩罚 / 思考
    "temp": lambda v: ["--temp", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "top_k": lambda v: ["--top-k", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "top_p": lambda v: ["--top-p", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "min_p": lambda v: ["--min-p", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "repeat_penalty": lambda v: ["--repeat-penalty", str(v)] if str(v).strip() not in ("1.0", "1.00", "", "default", "不配置") else None,
    # repeat-last-n：惩罚回看窗口（token 数，二进制默认 64）；default/64=省略
    "repeat_last_n": lambda v: ["--repeat-last-n", str(v)] if str(v).strip() not in ("", "64", "default", "不配置") else None,
    "presence_penalty": lambda v: ["--presence-penalty", str(v)] if str(v).strip() not in ("0", "0.0", "", "default", "不配置") else None,
    "frequency_penalty": lambda v: ["--frequency-penalty", str(v)] if str(v).strip() not in ("0", "0.0", "", "default", "不配置") else None,
    "seed": lambda v: ["--seed", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    # 思考模式（Qwen3 系 thinking）
    "reasoning": lambda v: ["--reasoning", str(v)] if str(v).strip() not in ("", "auto", "default", "不配置") else None,
    "reasoning_effort": lambda v: ["--reasoning-effort", str(v)] if str(v).strip() not in ("", "default", "不配置") else None,
    "reasoning_format": lambda v: ["--reasoning-format", str(v)] if str(v).strip() not in ("", "auto", "default", "不配置") else None,
}

# 不带取值的长 flag（消解冲突时不吞下一个 token）
_BOOL_LONG_FLAGS = {"warmup", "no-warmup", "swa-full", "no-cont-batching",
                    "cont-batching", "no-kv-offload", "kv-offload",
                    "mmproj-offload", "no-mmproj-offload",
                    # 无值布尔长旗标（12-03 修：漏列会让 _strip_flag_pairs 误把下一 token 当值吞掉，
                    # 如 --cpu-moe 同族剥离时吃掉随后的 --batch-size → 留下裸 2048）
                    "cpu-moe", "agent", "jinja"}

# 带取值的短旗标（单横杠，形如 -b N）：_strip_flag_pairs 剥离冲突族时须连同其值一起去掉，
# 否则只删旗标、留下裸值（12-03：batch 改短形 -b 后，用户覆盖 batch 时 panel 的 -b 被剥须吞掉 2048）。
# 其余短旗标（布尔/开关）默认无值，只删旗标。
_VAL_SHORT_FLAGS = {"b"}

# flag 别名族（冲突消解：用户自定义覆盖时按族去重；-c 与 --ctx-size 同族）
FLAG_ALIASES = [
    {"ctx-size", "c"}, {"threads", "t"}, {"batch-size", "b"}, {"ubatch-size", "ub"},
    {"cont-batching", "cb", "no-cont-batching", "nocb"}, {"prio"}, {"poll"},
    {"warmup", "no-warmup"}, {"dynamic-moe"}, {"flash-attn", "fa"},
    {"n-cpu-moe", "ncmoe", "cpu-moe", "cmoe"}, {"n-cpu-ffn", "ncffn"},
    {"moe-cache-mib"}, {"moe-cache-cpu-share"},
    {"cache-type-k", "ctk"}, {"cache-type-v", "ctv"}, {"cache-reuse"}, {"swa-full"},
    {"load-mode", "lm"}, {"numa"}, {"kv-offload", "kvo", "no-kv-offload", "nkvo"},
    {"temp", "temperature"}, {"top-k"}, {"top-p"}, {"min-p"},
    {"repeat-penalty", "rep-penalty"}, {"presence-penalty", "pre-penalty"},
    {"frequency-penalty", "freq-penalty"}, {"seed", "s"},
    {"reasoning", "rea"}, {"reasoning-effort"}, {"reasoning-format"},
    # PLE / 引擎注旗标族（12-05 qwen4exp 规划器改进）
    {"lazy-mode", "lzm"}, {"override-tensor", "ot"},
    {"ctx-checkpoints"}, {"parallel", "np"},
    # MTP 投机解码族（b12212 vanilla）
    {"spec-type"}, {"spec-draft-model", "model-draft"},
    {"spec-draft-n-max"}, {"spec-ngram-mod-n-max"},
    {"cache-type-k-draft", "ctkd"}, {"cache-type-v-draft", "ctvd"},
    # 多模态 / 视觉塔族
    {"mmproj"}, {"mmproj-offload", "mmproj-no-offload", "no-mmproj-offload"},
    {"mmproj-device"}, {"image-min-tokens"}, {"image-max-tokens"},
    # agent / jinja
    {"agent"}, {"jinja"},
]


def _flag_family(tok: str):
    """一个 flag token（'-c'/'--ctx-size'）所属别名族。"""
    bare = tok.lstrip("-")
    for fam in FLAG_ALIASES:
        if bare in fam:
            return frozenset(fam)
    return None


def _strip_flag_pairs(tokens: list, families: set) -> list:
    """删掉 tokens 中属于冲突族的 flag 及其取值（--flag value / -f value 形式）。"""
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        fam = _flag_family(tok) if tok.startswith("-") else None
        if fam and fam in families:
            if tok.startswith("--"):
                # 长旗标：非无值布尔旗标且未内联 = → 连同取值一起去掉
                take_value = (tok.lstrip("-") not in _BOOL_LONG_FLAGS and "=" not in tok)
            else:
                # 短旗标：仅「带取值」的（-VAL_SHORT_FLAGS，如 -b N）连同取值一起去掉，
                # 其余短旗标（布尔/开关）只删旗标本身
                take_value = len(tok) >= 2 and tok[1] in _VAL_SHORT_FLAGS
            i += 2 if take_value else 1
            continue
        out.append(tok)
        i += 1
    return out


def _strip_override_comments(s: str) -> str:
    """去掉自定义覆盖里的 # 注释行（行首 #，允许前导空白）。
    12-04：MoE 建议以 # 注释插入覆盖框、用户可原样保留；解析端统一忽略 # 行，
    否则 shlex 会把 # 与 CJK 切出垃圾 token、并把注释里的旗标误当真参。
    仅整行 # 注释被剥；用户去掉 # 的行才成为实际参数。行内 # 不处理（不建议用法）。"""
    return "\n".join(ln for ln in (s or "").splitlines()
                    if not ln.lstrip().startswith("#")).strip()


def merge_custom_overrides(cmd_tokens: list, override_args: str) -> tuple[list, list]:
    """把用户自定义参数字符串并入命令。同名 flag（含别名）以用户为准：
    先删掉生成侧冲突族的 flag，再把用户参数整体追加到末尾。
    返回 (新 token 列表, 被覆盖的冲突族可读列表)。
    注意：hit 只列「面板命令里真有该族」的（交集）——面板没有同名的用户 flag 属纯追加，不算覆盖。"""
    import shlex
    user = shlex.split(_strip_override_comments(override_args) or "")
    if not user:
        return cmd_tokens, []
    families = set()
    for tok in user:
        if tok.startswith("-"):
            fam = _flag_family(tok)
            if fam:
                families.add(fam)
    if not families:
        return cmd_tokens + user, []
    base = _strip_flag_pairs(cmd_tokens, families)
    overridden, _ = override_conflicts(cmd_tokens, override_args)
    return base + user, overridden


def override_conflicts(panel_cmd: list, override_args: str) -> tuple[list, list]:
    """面板命令（未含用户覆盖）vs 用户自定义覆盖 → 返回 (overridden, appended_only)。
    两项都是可读族名列表（族内别名用「或」连接）。
    - overridden    = 用户 flag 族 且 面板命令里也有该族 → 真「覆盖面板同名参数」
    - appended_only = 用户 flag 族 但 面板命令里没有 → 面板无同名、按原样追加（不是覆盖）"""
    import shlex
    user = shlex.split(_strip_override_comments(override_args) or "")
    user_fams, gen_fams = set(), set()
    for tok in user:
        if tok.startswith("-"):
            fam = _flag_family(tok)
            if fam:
                user_fams.add(fam)
    for tok in panel_cmd:
        if tok.startswith("-"):
            fam = _flag_family(tok)
            if fam:
                gen_fams.add(fam)

    def names(s):
        return sorted("或".join(sorted(f)) for f in s)
    return names(user_fams & gen_fams), names(user_fams - gen_fams)


def _has_cpu_experts(cmd) -> bool:
    """命令是否含 CPU 驻留专家：-ncmoe/--n-cpu-moe N>0，或 -cmoe/--cpu-moe。
    --moe-cache-mib 只对这种情形有效（给 CPU 专家配 GPU 缓存）。"""
    for i, x in enumerate(cmd):
        if x in ("--n-cpu-moe", "-ncmoe"):
            if i + 1 < len(cmd) and str(cmd[i + 1]).strip() not in ("0", ""):
                return True
        if x in ("--cpu-moe", "-cmoe"):
            return True
    return False


def _is_ik_binary(binary: str) -> bool:
    return "/ik/bin/" in (binary or "") or binary == globals().get("IK_BIN", "")


def _is_tosh4_binary(binary: str) -> bool:
    """tosh4 = 自研 tosh b1b770d build（~/qwen4-tosh/.../build-static），支持 Qwen4 但 MTP draft 加载失败。
    按路径特征识别（区别于 tosh app 官方引擎）。"""
    return "qwen4-tosh" in (binary or "") or "toshllm/vendor/llama.cpp" in (binary or "")


def is_mtp_model(st: dict) -> bool:
    """判断模型是否为 MTP 模型（含内嵌 MTP 头的完整模型）。
    优先：GGUF 元数据 mtp_layers > 0（prepare_model_stats 已提取）；
    兜底：文件名含 -MTP / mtpdraft 标记（不区分大小写）。"""
    if st.get("mtp_layers", 0) > 0:
        return True
    name = st.get("name", "").lower()
    return "-mtp" in name or "mtpdraft" in name


# ---------------------------------------------------------------- MTP 显存余量门
# ToshLLM 规划器规则（12-03 研究借鉴）："Auto uses DFlash when a compatible draft is
# installed and the memory planner leaves enough headroom. Forced ignores the safety
# reserve and warns if VRAM exceeds 95%." 翻译到我们：
# - auto 路径（面板 auto/默认）：draft/MTP头 装不进 VRAM 余量 → 不自动启用（防换大卡后 OOM）
# - 显式路径（用户手选 draft-mtp/mtp）：照开，但余量不足时打 95% 告警

def mtp_headroom(st: dict, hw: Hardware, plan: dict, p: dict, binary: str) -> dict:
    """MTP 显存余量门。返回 {ok, need_gb, free_gb, why, external}。
    ik 引擎内嵌 MTP（头权重已含在 file_gb 预算里）恒 ok；
    外部 draft 文件按文件实际大小；内嵌 MTP（vanilla/tosh）按 1 层 MTP 头估算。"""
    free = max(0.0, float(plan.get("vram_budget_gb") or 0.0)
               - float(plan.get("vram_need_gb") or 0.0))
    if _is_ik_binary(binary):
        return {"ok": True, "need_gb": 0.0, "free_gb": round(free, 2),
                "why": "ik 内嵌 MTP（预算已含头权重）", "external": False}
    draft_file = str(p.get("spec_draft_model", "")).strip()
    if draft_file not in ("", "off", "auto", "default", "不配置") and os.path.exists(draft_file):
        # 外部 draft（如 mtp-gemma-4-26B 240M）：文件实际大小 + 0.15g 激活/计算开销
        need = os.path.getsize(draft_file) / GiB + 0.15
        why = "外部 draft"
        external = True
    else:
        # 内嵌 MTP 头 ≈ 1 个模型层的字节 + 0.1g 开销（MTP 头通常只 1 层）
        layers = max(1, int(st.get("layers") or 1))
        per_layer = float(st.get("file_gb") or 0.0) / layers
        need = per_layer + 0.1
        why = "内嵌 MTP 头"
        external = False
    ok = need <= free + 1e-9
    if not hw.has_gpu or (binary and not engine_has_gpu_backend(binary)):
        # 无 GPU 机器 / 纯 CPU 引擎：MTP/draft 全走 CPU（unsloth ngram-mod 策略），VRAM 门不适用
        # （12-05：vanilla 预编译 = 纯 CPU 构建，即使机器有 16G 显存也用不上 → 门须按引擎放开）
        return {"ok": True, "need_gb": round(need, 2), "free_gb": round(max(free, 0.0), 2),
                "why": "CPU 引擎，MTP 走 CPU（VRAM 门不适用）", "external": external}
    return {"ok": ok, "need_gb": round(need, 2), "free_gb": round(free, 2),
            "why": why, "external": external}


# ---------------------------------------------------------------- KV/FA 耦合警告
# ToshLLM 调优经验（12-03 研究借鉴）：V 量化（-ctv 非 f16/auto）需 Flash Attention 内核
# 兜住；否则 attention 回落 CPU 随深度崩。K 量化 + V f16（k8v16 质量档）是"半内存成本近零"档。

def kv_fa_warning(kv_type_v: str, fa_on: bool) -> str | None:
    """V 缓存量化且 FA 未开 → 返回警告文案；否则 None。"""
    v = str(kv_type_v).strip()
    if v in ("", "auto", "default", "不配置", "f16"):
        return None
    if fa_on:
        return None
    return (f"⚠️ -ctv {v}（V 量化）需要 Flash Attention 兜底，当前 FA 未开："
            f"attention 会回落 CPU 且随上下文变长急剧变慢。"
            f"开 FA（面板 flash-attn=on）或把 V 改回 f16（k8v16 质量档）。")


def parse_server_actuals(lines: list[str]) -> dict:
    """计划 vs 实际 diff（Unsloth _vram_fit_context_length 思路，12-03 研究借鉴）：
    解析 llama-server 启动日志的关键行，返回实际生效值，供 GUI 与启动时 plan 对比。
    支持 vanilla 与 tosh 两种日志措辞（offloaded N/M layers / GPU offload N/M）。"""
    import re as _re
    out: dict = {}
    off_re = _re.compile(r"(?:offloaded|GPU offload(?:ed)?)\s+(\d+)\s*/\s*(\d+)\s+layers?", _re.I)
    ctx_re = _re.compile(r"n_ctx_seq\s*=\s*(\d+)")
    kvsize_re = _re.compile(r"KV size\s*=\s*(\d+)\s*tokens")
    b_re = _re.compile(r"n_batch\s*=\s*(\d+)")
    for line in lines:
        m = off_re.search(line)
        if m and "offloaded" not in out:
            out["offloaded"] = int(m.group(1))
            out["layers_total"] = int(m.group(2))
        m = ctx_re.search(line)
        if m and "ctx" not in out:
            out["ctx"] = int(m.group(1))
        m = kvsize_re.search(line)
        if m and "kv_tokens" not in out:
            out["kv_tokens"] = int(m.group(1))
        m = b_re.search(line)
        if m and "batch" not in out:
            out["batch"] = int(m.group(1))
    return out


def plan_actual_diff(plan: dict, actuals: dict) -> list[str]:
    """plan（启动时规划）vs actuals（server 日志实测）→ 差异行文案（无差异=[]）。"""
    lines: list[str] = []
    off, tot = actuals.get("offloaded"), actuals.get("layers_total")
    if off is not None and tot:
        want_all = str(plan.get("n_gpu_layers", 0)) in ("-1", "999") or int(plan.get("n_gpu_layers", 0)) >= tot
        want = tot if want_all else int(plan.get("n_gpu_layers", 0) or 0)
        if off < want:
            lines.append(f"ℹ 实际 vs 计划：GPU 层 offloaded {off}/{tot}（计划 {want}）"
                         f"——显存不足被引擎自动缩水；可用 --n-cpu-moe/--n-cpu-ffn 显式切分或降 ctx")
        else:
            lines.append(f"ℹ 实际 vs 计划：GPU 层 offloaded {off}/{tot}（符合计划）")
    if actuals.get("ctx"):
        pctx = int(plan.get("ctx") or 0)
        if pctx and actuals["ctx"] < pctx:
            lines.append(f"ℹ 实际 vs 计划：n_ctx_seq={actuals['ctx']}（计划 {pctx}）"
                         f"——上下文被自动缩档；显存/RAM 吃紧时正常，需要长上下文可降 KV 档或加显存")
    return lines


def build_command(st: dict, hw: Hardware, plan: dict, binary: str,
                  port: int = 8080, host: str = "127.0.0.1", extra: list | None = None,
                  params: dict | None = None,
                  override_args: str = "",
                  clear_mode: str = "override") -> list:
    """把 plan 翻译成 llama-server 参数（本地自动探测最高 bin/llama-b*；llama-server / llama-cli 通用）；
    --dynamic-moe 开关仅 tosh 系引擎下发；moe-cache-* 等 CPU 专家旗标由 FLAG_MAP 统一下发（高级用途，面板已无控件）。
    clear_mode:
      - "override"（默认）：框架 + 面板参数（default 跳过）+ 用户 override（去重）
      - "clear"：仅框架（binary -m 模型 --host --port）+ 用户 override，**无任何自动参数**"""
    cmd = [binary, "-m", st["path"], "--host", host, "--port", str(port)]
    if clear_mode == "clear":
        # 清空模式：不加任何面板/自动参数，直接加用户自定义覆盖
        _ovr = _strip_override_comments(override_args)
        if _ovr:
            import shlex
            cmd += shlex.split(_ovr)
        return cmd
    p = dict(params or {})
    # --lora 仅 vanilla 引擎支持（ik fork 报 token_embd 形状错 / tosh 未验证）→ 非 vanilla 剥掉，防 ik 拒载
    _lora_v = str(p.get("lora", "")).strip()
    if _lora_v not in ("", "off", "auto", "default", "不配置") and (_is_ik_binary(binary) or "ToshLLM" in binary):
        p.pop("lora", None)
    # ngl：面板可显式指定（含预填的具体数字）；auto 时按 plan 走；default 不下发
    ngl_param = str(p.get("ngl", "auto")).strip()
    ngl_skip = ngl_param in ("", "default", "不配置")
    ngl_auto = ngl_param in ("", "auto", "default", "不配置", "None")
    ngl_val = plan.get("n_gpu_layers", 0)
    # 11-13 定规（主人）：面板无 n-cpu-moe 数字字段 → 一律不自动注入 --n-cpu-moe；
    # 命令只含面板有字段的参数。MoE 全专家上显存的 OOM 风险降级为 estimate() 的
    # oom_risk 提示（GUI info 红字），用户需要时把 `--n-cpu-moe N` 复制进自定义参数框。
    if ngl_skip:
        # 用户显式选 default → 完全不下发 -ngl（二进制默认 -1=尽量卸载）
        pass
    elif not ngl_auto:
        # 用户/预填显式指定 ngl（具体数字） → 直接采用（优先于 plan）
        # 12-03 定规：即使是 ik 引擎，用户显式填的数字也原样下发（GUI ⚠ 告警 ik 无此旗标）
        cmd += ["-ngl", ngl_param]
    elif _is_ik_binary(binary):
        # 12-03 主人定规「ik 清默认」：ik 纯 CPU，-ngl 无意义。规划器默认（auto/None）→
        # 默认不下发 -ngl；用户若显式选了具体数字仍走上面分支下发（+ GUI 告警）。
        pass
    elif ngl_val > 0:
        cmd += ["-ngl", str(ngl_val)]
    elif ngl_val == -1:
        if st.get("is_moe"):
            # MoE 拆分：-ngl 999（全层上 GPU）；是否配 --n-cpu-moe 由用户显式决定
            cmd += ["-ngl", "999"]
        else:
            # dense cpu_partial：部分卸载（ngl=一半层），用户可再调
            half = int(st.get("layers", 0) // 2)
            if half > 0:
                cmd += ["-ngl", str(half)]
    else:
        # ngl_val == 0 → 全 CPU
        cmd += ["-ngl", "0"]
    # 面板参数（FLAG_MAP）：默认值省略；冲突族由 merge_custom_overrides 消解
    # 旧版面板键 cache_type 兼容：未拆 k/v 时映射到两个
    if "cache_type" in p and "cache_type_k" not in p and "cache_type_v" not in p:
        p = dict(p)
        p["cache_type_k"] = p.pop("cache_type")
        p["cache_type_v"] = p["cache_type_k"]
    # MTP 引擎感知：面板概念 "mtp" → ik 用 "mtp:n_max=1,p_min=0.0"，vanilla/tosh 用 "draft-mtp"
    if str(p.get("spec_type", "")).strip() == "mtp":
        p = dict(p)
        p["spec_type"] = "mtp:n_max=1,p_min=0.0" if _is_ik_binary(binary) else "draft-mtp"
    # MTP 自动启用 + 概念值解析（参照 unsloth PR #5527）：
    # - 面板 spec_type 为 "auto"（信号值）/"default"/空/"不配置" 且模型为 MTP 模型 → 自动启用；
    #   显式概念值 "draft-mtp"/"mtp"（GUI 12-03 起把 auto 解析成这两个可见值）同样套用设备 preset
    # - 引擎感知：ik → "mtp:n_max=1,p_min=0.0"（ik 内嵌 MTP 格式，n_max 写在值里）；
    #   vanilla/tosh → "draft-mtp" + 设备 preset（GPU/Metal n-max 6；纯 CPU/Mac n-max 3 + ngram-mod 链）
    # - 用户显式覆盖优先：override_args 含 --spec-type / --spec-default 时不自动套用
    spec_val = str(p.get("spec_type", "auto")).strip()
    user_spec_override = "--spec-type" in (override_args or "") or "--spec-default" in (override_args or "")
    _SPEC_AUTO = ("auto", "default", "", "不配置")
    _SPEC_EXPL = ("draft-mtp", "mtp")
    # 12-05 qwen4exp：主文件无内嵌 MTP 头但同目录有独立 mtp-*.gguf draft → 也走启用
    _mtp_sibling = None
    if st.get("arch") == "qwen4exp" or is_mtp_model(st):
        _mtp_sibling = suggest_mtp_draft(st)
    # 12-05 主人定规（修订）：qwen4exp 特殊架构 → MTP 自动开（n-max 1），默认生效；
    # 用户可显式关（spec_type=off）/ 覆盖。非 qwen4exp 保持 12-05 默认关（是否启用由
    # 用户定，MTP 建议行仍由 override_suggestions() 以 # 建议自动填进覆盖框、用户去 # 应用）。
    _q4_mtp_auto = (st.get("arch") == "qwen4exp" and (is_mtp_model(st) or _mtp_sibling)
                    and spec_val in _SPEC_AUTO and not user_spec_override)
    if user_spec_override:
        _mtp_trigger = False
    elif spec_val in _SPEC_EXPL:
        # 用户显式选 MTP/draft-mtp：内嵌 MTP 或 qwen4exp 同目录 sibling 都启用
        _mtp_trigger = is_mtp_model(st) or (st.get("arch") == "qwen4exp" and _mtp_sibling)
    else:  # spec_val in _SPEC_AUTO（信号值）或 "off"（off 不在 _SPEC_AUTO → _q4_mtp_auto 为 False）
        # qwen4exp 特殊架构自动开；其余 arch 保持 off（用户定）
        _mtp_trigger = _q4_mtp_auto
    # 12-07：tosh4（自研 b1b770d build）MTP draft 加载实测失败（"failed to load draft model"），
    # 投机不可用 → 对 tosh4 关 MTP：auto 场景仅关触发；用户显式开则降级 off + 告警（速度改由 TOSH_CBP 保底）
    if _is_tosh4_binary(binary):
        if spec_val in _SPEC_EXPL:
            p = dict(p)
            p["spec_type"] = "off"
            p["spec_draft_model"] = ""
            p["spec_draft_n_max"] = ""
        _mtp_trigger = False
        if spec_val in _SPEC_EXPL or _q4_mtp_auto:
            plan.setdefault("warnings", []).append(
                "⚠️ tosh4（自研 build）MTP draft 加载实测失败（failed to load draft model），本次已关 MTP 投机；"
                "速度由堡垒配方保底（TOSH_FA_AMD=1 + TOSH_CBP=1 + load-mode none + 2 槽 KV unified + dynamic-moe，"
                "Qwen4@64K 热态 ≈60 t/s）")
    if _mtp_trigger:
        p = dict(p)
        if _mtp_sibling and str(p.get("spec_draft_model", "")).strip() in ("", "default", "auto", "不配置"):
            p["spec_draft_model"] = _mtp_sibling   # 独立 draft 文件（headroom 按实际大小计）
        _head = mtp_headroom(st, hw, plan, p, binary)
        # qwen4exp 架构自动开视同「显式强开」：余量不足仍启用 + 95% 告警（主人定规默认生效）
        _explicit = spec_val in _SPEC_EXPL or _q4_mtp_auto
        if _explicit or _head["ok"]:
            if _is_ik_binary(binary):
                p["spec_type"] = "mtp:n_max=1,p_min=0.0"   # ik 内嵌 MTP（不另发 draft 参数）
            else:
                p["spec_type"] = "draft-mtp"
                # 设备 preset（面板 n-max 是默认值才套用；用户显式选了具体值则保留用户值）
                _nm = str(p.get("spec_draft_n_max", "")).strip()
                _is_tosh = "tosh" in binary.lower()
                # qwen4exp（12-05 社区实测）：n_max=1 为最优工况（接受率 ~0.9）；n≥2 接受率骤降
                if st.get("arch") == "qwen4exp":
                    _preset_nmax = "1"
                else:
                    # 12-03 实测封顶：tosh --spec-draft-n-max 上限 5（传 6 → "invalid argument" 启动失败）；
                    # vanilla 接受 6。GPU 档 tosh 用 5 / vanilla 用 6，纯 CPU 用 3
                    _preset_nmax = "5" if (_is_tosh and hw.has_gpu) else ("6" if hw.has_gpu else "3")
                if _nm in ("", "default", "不配置"):
                    p["spec_draft_n_max"] = _preset_nmax
                elif _is_tosh and _nm not in ("", "default", "不配置"):
                    try:
                        if int(_nm) > 5:
                            p["spec_draft_n_max"] = "5"
                            plan.setdefault("warnings", []).append(
                                f"⚠️ tosh 引擎 --spec-draft-n-max 上限 5：面板值 {_nm} 已钳到 5（传 6+ 会启动失败）")
                    except ValueError:
                        pass
                if not hw.has_gpu and st.get("arch") != "qwen4exp":
                    # CPU/Mac 串 ngram-mod（unsloth preset；这三键非面板键，直接注入）。
                    # qwen4exp 不串：draft-mtp 已覆盖投机，串 ngram-mod 徒增 CPU 开销（12-05）
                    p.setdefault("spec_ngram_mod_n_match", "24")
                    p.setdefault("spec_ngram_mod_n_min", "48")
                    p.setdefault("spec_ngram_mod_n_max", "6")
                    p["_mtp_chain_ngram"] = True  # 标记需追加第二个 --spec-type ngram-mod
            if _explicit and not _head["ok"]:
                # 显式强开（ToshLLM 规则：forced 忽略安全预留，但打 95% 告警）；
                # 幂等：_refresh_recommend 会对同一 plan 调两次 build_command，防重复 append
                if not plan.get("_mtp_force_warned"):
                    plan["_mtp_force_warned"] = True
                    plan.setdefault("warnings", []).append(
                        f"⚠️ MTP 强制启用：VRAM 余量 ~{_head['free_gb']}g < 需 ~{_head['need_gb']}g（{_head['why']}），"
                        f"显存将 >95% 占用，有 OOM/掉速风险")
        # 12-05：auto 档不再触发 MTP（主人新定规：是否启用由用户定）→ 原「auto+余量不足→
        # 不自动启用」（plan["mtp_auto_skip"]，GUI 日志 2730/2806 行同步移除）的死分支删除；
        # 显式档余量不足仍启用（95% 告警），不擅自降级用户决定。
    spec_on = str(p.get("spec_type", "off")).strip() not in ("", "off", "none", "default", "auto", "不配置")
    # --dynamic-moe 仅 tosh 系二进制支持（ToshLLM.app / b12650-tosh 等）；vanilla/ik 忽略该开关
    tosh_family = "tosh" in binary.lower()
    cmoe_on = str(p.get("cpu_moe", "off")).strip() == "on"
    for key, val in p.items():
        if key in ("spec_draft_model", "spec_draft_n_max", "spec_draft_cache_type_k", "spec_draft_cache_type_v") and not spec_on:
            continue  # MTP/投机解码关闭时不单独下发 draft 参数（含 draft cache 类型）
        if key == "dynamic_moe" and not tosh_family:
            continue  # --dynamic-moe 仅 tosh 引擎，vanilla/ik 下发会报未知旗标
        if key == "ncpu_moe" and cmoe_on:
            continue  # --cpu-moe 已含全部专家上 CPU，-ncmoe 冗余
        if p.get("_mtp_chain_ngram") and key in ("spec_ngram_mod_n_match", "spec_ngram_mod_n_min", "spec_ngram_mod_n_max"):
            continue  # chained 模式：ngram-mod 三参数由下方与第二个 --spec-type ngram-mod 一起下发（防重发）
        fn = FLAG_MAP.get(key)
        if fn is None:
            continue
        out = fn(str(val))
        if out:
            cmd += out
    # CPU/Mac MTP chained 模式：追加第二个 --spec-type ngram-mod（unsloth preset）
    if p.get("_mtp_chain_ngram"):
        cmd += ["--spec-type", "ngram-mod"]
        # ngram-mod 专属参数紧跟在第二个 --spec-type 后（与 unsloth 参考命令顺序一致）
        for k in ("spec_ngram_mod_n_match", "spec_ngram_mod_n_min", "spec_ngram_mod_n_max"):
            if k in p:
                fn = FLAG_MAP.get(k)
                if fn:
                    out = fn(str(p[k]))
                    if out:
                        cmd += out
    if extra:
        cmd += extra
    cmd = merge_custom_overrides(cmd, override_args)[0]
    # ── 12-05 主人定规（修订）：qwen4exp 特殊架构自动配置（默认开、用户可显式关/覆盖）──
    # 四项架构件直接进命令；用户在覆盖框已设同名族旗标则让位（用户值赢，规划器不硬灌）。
    # ① PLE SSD 懒存（大 n-gram 表留 NVMe，需引擎支持 --lazy-mode；ik 不支持→跳+告警）
    # ② MTP 自动开（见上方 MTP 触发逻辑；n-max 1）—— tosh4 MTP draft 加载实测失败（12-07），auto 仅关触发
    # ③ 槽位：tosh4 堡垒配方 = --parallel 2 --kv-unified（tosh app 同款）；其他 tosh 系 = -np 1
    # ④ --ctx-checkpoints 0（per-step spec checkpoint 上游拒绝）
    if st.get("arch") == "qwen4exp":
        _is_t4 = _is_tosh4_binary(binary)   # 12-07 堡垒配方（仅 tosh4；其他 tosh 系保持旧配方）
        _ple = ple_lazy_flags(st)
        if _ple and _binary_supports_flag(binary, "--lazy-mode") \
                and "--lazy-mode" not in cmd and "-ot" not in cmd:
            if "--load-mode" not in cmd and "-lm" not in cmd:
                # 12-07 堡垒：tosh4 用 load-mode none（权重全 host RAM，DMoE 自动分层
                # VRAM-hot/RAM-warm/NVMe-cold），配 cache-ram 把 KV 挪 host 腾 VRAM 给专家 arena；
                # 其他 tosh 系保持 mmap
                cmd += ["--load-mode", "none" if _is_t4 else "mmap"]
            cmd += ["--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
        if _is_t4 and "--parallel" not in cmd and "-np" not in cmd and "--kv-unified" not in cmd:
            # 12-07 堡垒：tosh4 用 2 槽共享 KV（tosh app 配方，实测破 60 t/s）
            cmd += ["--parallel", "2", "--kv-unified"]
        elif "-np" not in cmd and "--parallel" not in cmd:
            cmd += ["-np", "1"]
        if "--ctx-checkpoints" not in cmd and _binary_supports_flag(binary, "--ctx-checkpoints"):
            cmd += ["--ctx-checkpoints", "0"]
        # Qwen4 走 tosh 系引擎（tosh4 独立引擎）：DMoE 是提速杠杆（专家 VRAM/RAM 驻留规划）
        # → tosh 系默认开，用户可在覆盖框显式 --dynamic-moe off
        if tosh_family and "--dynamic-moe" not in cmd:
            cmd += ["--dynamic-moe", "on"]
        # 12-07 堡垒：tosh4 大 ctx 不再拖速（load-mode none + 2 槽 KV unified + dynamic-moe
        # + TOSH_FA_AMD=1 + TOSH_CBP=1 → Qwen4@64K 热态破 60 t/s）；旧 mmap+np1 的
        # "大 ctx 降速"提示只对非 tosh4 的 tosh 系保留。
        if tosh_family and not _is_t4 and isinstance(plan, dict):
            _cctx = 0
            for _i, _tok in enumerate(cmd):
                if _tok in ("-c", "--ctx-size") and _i + 1 < len(cmd):
                    try:
                        _cctx = int(cmd[_i + 1])
                    except ValueError:
                        pass
            if _cctx > 16384:
                plan.setdefault("warnings", []).append(
                    f"⚠️ tosh+DMoE：ctx={_cctx} 较大，挤占专家 VRAM arena，decode 降速"
                    f"（实测 65536≈34 t/s vs 4096≈52 t/s）；追求极限速度可在面板把 ctx 降到 4096–8192")
        if _is_t4 and isinstance(plan, dict):
            plan.setdefault("warnings", []).append(
                "🏰 tosh4 堡垒配方：load-mode none + 2 槽 KV unified + dynamic-moe + FA_AMD + CBP"
                "（Qwen4@64K 热态 ≈60 t/s；tg 随 VRAM arena 缩放，系统越闲越快）")
    # --moe-cache-mib / --moe-cache-cpu-share：面板值一律原样下发（主人定规：规划器只提建议、不做决定，
    # 即使该引擎下会致装载失败也保留用户数据）。有效性告警由 GUI 信息面板给出（非 tosh 引擎 / 无 CPU 专家
    # → 该 flag 无效或报 "MoE cache requires a GPU backend"；仅 tosh 系 Metal 构建有 GPU backend 可用）。
    # 12-03 实测：vanilla b12927/b12950 纯 CPU（--list-devices 仅 BLAS）→ 无 GPU backend；tosh 有 MTL0。
    # 12-03 主人定规（规划器只提建议、不做决定、不删面板数据）：ik 引擎的 -ngl/--agent/
    # --cache-reuse 也一律原样下发，不再剔除。ik 是纯 CPU fork，无这些旗标 → 若在 ik 上
    # 带这些参数会在 arg-parse 阶段报错退出（比 moe-cache 的装载期失败更前置）；有效性 ⚠ 告警
    # 由 GUI 信息面板给出（提示切引擎或清除）。
    # --cpu-affinity 自动注入（c9643ae+ P 核 pin，35B tg128 实测 +4.1%）保留——这是"加值"非"删值"。
    # PLE n-gram 表留 NVMe（12-05 qwen4exp 规划器改进）：模型带 PLE 表且引擎支持
    # --lazy-mode → 自动注 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
    # （用户 override 可按族覆盖）；引擎不支持 → 告警（表将全进 RAM）
    _ple = ple_lazy_flags(st)
    if _ple:
        if "--lazy-mode" in cmd or "-ot" in cmd:
            plan["_ple_applied"] = True   # 已应用（qwen4exp 架构自动注 或 用户去 #）
        elif _binary_supports_flag(binary, "--lazy-mode"):
            # 引擎支持 lazy：qwen4exp 架构自动注应已注入 —— 没注入 = 用户显式关/冲突；
            # 非 qwen4exp 保持 12-05 建议制（用户去 # 应用）
            if not plan.get("_ple_warned"):
                plan["_ple_warned"] = True
                if st.get("arch") == "qwen4exp":
                    plan.setdefault("warnings", []).append(
                        "ℹ️ PLE SSD 懒存未启用（qwen4 架构自动注被跳过）：覆盖框已显式关 --lazy-mode/-ot 或同族冲突；"
                        "去覆盖框对应行即恢复架构自动注")
                else:
                    plan.setdefault("warnings", []).append(
                        f"⚠️ PLE 建议未应用：n-gram 表（~{float(st.get('ple_gb', 0) or 0):.1f}G）将全量进 RAM；"
                        f"覆盖框 PLE 建议行（# --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU）去 # 可留 NVMe")
        else:
            if not plan.get("_ple_warned"):
                plan["_ple_warned"] = True
                plan.setdefault("warnings", []).append(
                    f"⚠️ 模型含 PLE n-gram 表（~{float(st.get('ple_gb', 0) or 0):.1f}G）但当前引擎不支持 "
                    f"--lazy-mode：表将全量进 RAM；换 vanilla 官方构建（b13002+）可留 NVMe")
    # qwen4exp 架构专属选项（12-05 社区实测 + 上游 issue/commit）：
    # -np 1（默认 4 slot 的 KV 4× 分配在大 ctx 崩/OOM；MTP 多 slot 崩溃 #33673）
    # --ctx-checkpoints 0（qwen4exp per-step spec checkpoint 被上游明确拒绝，PLE conv 尾未覆盖；
    #  且本机 Metal 驱动上该路径断言崩溃 12-05 实测）
    # 12-05 主人定规（修订）：qwen4exp 架构自动注（-np 1 / --ctx-checkpoints 0 直接进命令），
    # 用户在覆盖框显式设同名族则让位；未应用（用户显式关/引擎不支持）→ 提示。
    if st.get("arch") == "qwen4exp":
        if (("-np" in cmd or "--parallel" in cmd) and "--ctx-checkpoints" in cmd):
            plan["_q4_applied"] = True
        elif not plan.get("_q4_warned"):
            plan["_q4_warned"] = True
            plan.setdefault("warnings", []).append(
                "ℹ️ qwen4 架构自动配置未全量生效：-np 1 / --ctx-checkpoints 0 未自动注（覆盖框已显式设该族、用户值赢，"
                "或引擎不支持该旗标）；去覆盖框对应行即恢复架构自动注")
    if _is_ik_binary(binary):
        # c9643ae+ 新旗标 --cpu-affinity：仅当该 ik 二进制支持时才注入（旧 11f5e7c 无此旗标）；
        # 用户 override 已含则不重复。
        if "--cpu-affinity" not in cmd and _ik_supports_cpu_affinity(binary):
            cmd.append("--cpu-affinity")
    return cmd


_IK_CPU_AFFINITY_OK = None  # 缓存：当前 ik 二进制是否支持 --cpu-affinity

def _ik_supports_cpu_affinity(binary: str) -> bool:
    """探测 ik 二进制 --help 是否含 --cpu-affinity（c9643ae+ 有，11f5e7c 旧版无）。
    结果进程内缓存；探测失败/超时按 False 处理（宁缺毋滥，防旧版被拒）。"""
    global _IK_CPU_AFFINITY_OK
    if _IK_CPU_AFFINITY_OK is None:
        ok = False
        try:
            import subprocess
            out = subprocess.run([binary, "--help"], capture_output=True,
                                 text=True, timeout=20)
            ok = "--cpu-affinity" in (out.stdout or "") + (out.stderr or "")
        except Exception:
            ok = False
        _IK_CPU_AFFINITY_OK = ok
    return _IK_CPU_AFFINITY_OK


# ---------------------------------------------------------------- 引擎 GPU 后端探测
# 12-05（Qwen4 vanilla 规划）：vanilla 预编译 b129xx-b130xx 为纯 CPU 构建
# （--list-devices 仅 BLAS:Accelerate，#139/#139-12-05 实测），ik 纯 CPU AVX2，
# 只有 tosh 与源码 Metal 构建有 GPU 后端。规划/预填必须按引擎真实能力走：
# 纯 CPU 引擎上按 16G 显存做的 MoE GPU 切分是误导性建议（moe-cache 等旗标也会报
# "requires a GPU backend" 拒载）。

_ENGINE_GPU_CACHE: dict = {}

_BIN_FLAG_CACHE: dict = {}

def _binary_supports_flag(binary: str, flag: str) -> bool:
    """探测二进制是否支持某长旗标（-h 文本）。进程内缓存；探测失败按 False。"""
    key = f"{binary}::{flag}"
    if key not in _BIN_FLAG_CACHE:
        ok = False
        try:
            out = subprocess.run([binary, "-h"], capture_output=True,
                                 text=True, timeout=30)
            ok = flag in (out.stdout or "") + (out.stderr or "")
        except Exception:
            ok = False
        _BIN_FLAG_CACHE[key] = ok
    return _BIN_FLAG_CACHE[key]


def engine_has_gpu_backend(binary: str) -> bool:
    """该引擎二进制是否有 GPU（Metal/CUDA/Vulkan）计算后端。结果进程内缓存。
    ik 恒 False；探测失败/超时回退 True（tosh/未知引擎按有 GPU 处理，不破坏既有用法）。"""
    if _is_ik_binary(binary):
        return False
    key = binary
    if key in _ENGINE_GPU_CACHE:
        return _ENGINE_GPU_CACHE[key]
    has = True
    try:
        out = subprocess.run([binary, "--list-devices"], capture_output=True,
                             text=True, timeout=30)
        txt = (out.stdout or "") + (out.stderr or "")
        has = any(k in txt for k in ("MTL0", "CUDA", "Vulkan", "HIP"))
    except Exception:
        has = True
    _ENGINE_GPU_CACHE[key] = has
    return has


def no_gpu_hw(hw: Hardware) -> Hardware:
    """纯 CPU 引擎用的规划口径：同 RAM/CPU 配置、无可用 GPU。"""
    from dataclasses import replace
    h2 = replace(hw, gpus=[])
    h2.metal_compute = False
    h2.vulkan_compute = False
    return h2


# ---------------------------------------------------------------- PLE / MTP draft 建议

def ple_lazy_flags(st: dict) -> list:
    """模型带 PLE n-gram 表（per_layer_token_embd）时需要的常驻排除旗标。"""
    if float(st.get("ple_gb", 0.0) or 0.0) >= 1.0:
        return ["--load-mode", "mmap", "--lazy-mode", "on",
                "-ot", "per_layer_token_embd=CPU"]
    return []


def suggest_mtp_draft(st: dict) -> str | None:
    """同目录独立 MTP draft 文件探测（unsloth/ggml-org 约定：mtp-<模型名>-<量化>.gguf）。
    主文件无内嵌 MTP 头（mtp_layers=0）时，Qwen4 系用独立 draft 做投机解码。"""
    global _MTP_DRAFT_CACHE
    key = st.get("path", "")
    if not key:
        return None
    if key in _MTP_DRAFT_CACHE:
        return _MTP_DRAFT_CACHE[key]
    res = None
    if int(st.get("mtp_layers", 0) or 0) == 0:
        d = os.path.dirname(key)
        base = os.path.basename(key)
        import re as _re
        core = _re.split(r"[-_](?:UD-)?(?:IQ|Q|BF|F|PQ|PTQ)\d", base)[0]
        if d and core and os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                fl = f.lower()
                if fl.startswith("mtp") and core.lower() in fl and fl.endswith(".gguf"):
                    res = os.path.join(d, f)
                    break
    _MTP_DRAFT_CACHE[key] = res
    return res

_MTP_DRAFT_CACHE: dict = {}


def override_suggestions(st: dict, hw, plan: dict, binary: str, params: dict,
                         override_args: str = "") -> list:
    """12-05 主人新定规：规划器建议值 → 自动填进自定义覆盖框作 # 建议，由用户决定是否应用（去 #）。
    返回建议行列表（每行 = 一条原始旗标串，不带 #；GUI 写入时统一加 # 前缀）。绝不自注进命令。
    - MoE 规划建议值（--n-cpu-moe / --ubatch-size / --moe-cache-mib）
    - MTP/投机解码行（模型有 MTP 能力且用户未显式启用、覆盖框未含 --spec-type；
      ik 引擎不建议 —— 面板显式选 mtp 走引擎翻译；n-max 套设备 preset，qwen4exp 恒 1；
      qwen4exp 不再发 —— MTP 已由 build_command 架构自动注）
    - PLE 三件套（--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU；引擎支持 --lazy-mode 才提；
      qwen4exp 不再发 —— PLE 已由 build_command 架构自动注）
    - （qwen4 独特选项 -np 1 / --ctx-checkpoints 0 不再发 # 建议 —— 已架构自动注，用户覆盖框设同名族即让位）
    用户覆盖已含同名旗标（# 行不计）→ 该项跳过（去重，不重复建议）。"""
    ovr = _strip_override_comments(override_args or "")
    sugs: list = []
    if st.get("is_moe"):
        if "n_cmoe_recommended" in plan and "--n-cpu-moe" not in ovr:
            sugs.append(f"--n-cpu-moe {plan['n_cmoe_recommended']}")
        if "ubatch_recommended" in plan and "--ubatch-size" not in ovr:
            sugs.append(f"--ubatch-size {plan['ubatch_recommended']}")
        if plan.get("moe_cache_mib_recommended", 0) > 0 and "--moe-cache-mib" not in ovr:
            sugs.append(f"--moe-cache-mib {plan['moe_cache_mib_recommended']}")
    spec_val = str(params.get("spec_type", "off")).strip()
    # 12-05 主人定规（修订）：qwen4exp 的 MTP 已由 build_command 架构自动注（n-max 1）→
    # 不再给 q4 发 MTP # 建议行（冗余）；非 q4 的 MTP 模型保持 # 建议（用户去 # 启用）。
    if (not _is_ik_binary(binary) and spec_val not in ("draft-mtp", "mtp")
            and st.get("arch") != "qwen4exp" and "--spec-type" not in ovr):
        _sib = suggest_mtp_draft(st) if st.get("arch") == "qwen4exp" else None
        if is_mtp_model(st) or _sib:
            # 设备 preset（与显式档同口径）：qwen4exp n_max=1（12-05 实测最优）；
            # tosh+GPU 5 / GPU 6 / 纯 CPU 3（12-03 实测封顶）
            _nm = ("1" if st.get("arch") == "qwen4exp"
                   else ("5" if ("tosh" in binary.lower() and hw.has_gpu)
                         else ("6" if hw.has_gpu else "3")))
            _line = "--spec-type draft-mtp"
            if _sib:
                _line += f" --spec-draft-model {_sib}"
            _line += f" --spec-draft-n-max {_nm}"
            sugs.append(_line)
            if not hw.has_gpu and st.get("arch") != "qwen4exp":
                # CPU/Mac 串 ngram-mod 建议行（unsloth preset；qwen4exp 不串，12-05 实测徒增 CPU 开销）
                sugs.append("--spec-type ngram-mod --spec-ngram-mod-n-match 24 "
                            "--spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 6")
    # PLE SSD 懒存 # 建议行：qwen4exp 已由 build_command 架构自动注（引擎支持 --lazy-mode 时）→
    # 不再给 q4 发 PLE # 建议行（冗余）；非 q4 的 PLE 模型保持 # 建议（用户去 # 应用）。
    if (ple_lazy_flags(st) and _binary_supports_flag(binary, "--lazy-mode")
            and st.get("arch") != "qwen4exp"
            and "--lazy-mode" not in ovr and "-ot" not in ovr):
        _l = ""
        if str(params.get("load_mode", "")).strip() in ("", "default", "off", "不配置"):
            _l += "--load-mode mmap "
        _l += "--lazy-mode on -ot per_layer_token_embd=CPU"
        sugs.append(_l.strip())
    # 12-05 主人定规（修订）：qwen4exp 的 -np 1 / --ctx-checkpoints 0 已由 build_command 架构
    # 自动注（用户覆盖框已设同名族则让位）→ 不再发 # 建议行（冗余）。故 q4 专属建议块删除。
    return sugs


def latest_vanilla_bin() -> str:
    """本地兜底：扫描 bin/llama-b*/llama-server，取最高 build 号。
    升级 llama 只需在 bin/ 放新的 llama-bXXXX/ 目录，无需改代码。"""
    bindir = os.path.join(BASE, "bin")
    best_num, best_path = 0, os.path.join(bindir, "llama-b12212", "llama-server")
    if os.path.isdir(bindir):
        for d in os.listdir(bindir):
            m = re.match(r"^llama-b(\d+)$", d)
            if m and os.path.isfile(os.path.join(bindir, d, "llama-server")):
                if int(m.group(1)) > best_num:
                    best_num, best_path = int(m.group(1)), os.path.join(bindir, d, "llama-server")
    return best_path


def _find_vanilla_bin() -> str:
    import shutil
    p = shutil.which("llama-server")
    if p:
        return p
    return latest_vanilla_bin()
VANILLA_BIN = _find_vanilla_bin()
TOSH_BIN = "/Applications/ToshLLM.app/Contents/Resources/bin/llama-server"
IK_BIN = "/Volumes/CT/ik/bin/llama-server"    # 第三引擎：ik_llama.cpp（纯 CPU AVX2，本机 35B MoE 最快 ~20 t/s）
# 第四引擎 tosh4：独立 tosh Metal 引擎（b1b770d + Qwen4 forward-port + DMoE），可自主更新/重定基座。
# 支持 qwen4exp（Qwen4-35B-A3B），16G 卡实测 ~48 t/s warm（tosh app 0.88.2 不支持 Qwen4，故另起炉灶）。
# 默认 = 本机构建产物路径；gui.py 的 tosh4_bin 配置可覆盖，_refresh_engbar 同步到 _rec.TOSH4_BIN。
TOSH4_BIN = os.path.expanduser("~/qwen4-tosh/toshllm/vendor/llama.cpp/build-static/bin/llama-server")


def pick_engine(st: dict, hw: Hardware, forced: str = "auto") -> tuple:
    """返回 (engine, binary, notes)。forced: auto/vanilla/tos/tosh4/ik（GUI 引擎单选）。
    实测（Gemma4-26B-A4B 纯 CPU）：ToshLLM 13.4 t/s > vanilla 9.3 t/s。
    - qwen4exp（Qwen4 系）：tosh app 不支持 → tosh4 独立 Metal 引擎（DMoE，支持 Qwen4；
      tosh4 二进制缺失时回退 vanilla 官方构建）
    - 其余 MoE / 有 Metal 计算 GPU → tosh（app，AutoMemoryPlan 最优切分）
    - 无 GPU → vanilla
    """
    tosh_ok = os.path.exists(TOSH_BIN)
    tosh4_ok = os.path.exists(TOSH4_BIN)
    notes = []
    arch = st.get("arch", "")
    if arch == "qwen4exp":
        if tosh4_ok:
            engine = "tosh4"
            reason = f"arch={arch}（Qwen4 系）→ tosh4 独立 Metal 引擎（DMoE，支持 Qwen4）"
        else:
            engine = "vanilla"
            reason = f"arch={arch}（Qwen4 系）tosh4 独立引擎二进制缺失 → vanilla 官方构建"
    elif st.get("is_moe"):
        engine = "tosh"
        reason = "MoE 模型 → ToshLLM（CPU MoE 内核实测更快）"
    elif hw.metal_compute:
        engine = "tosh"
        reason = "有 Metal 计算 GPU → ToshLLM（VRAM/CPU 最优切分）"
    else:
        engine = "vanilla"
        reason = "无 Metal 计算 GPU（显存仅显示）→ vanilla CPU 后端"
    notes.append(reason)
    if not tosh_ok:
        if engine == "tosh":
            notes.append("但 ToshLLM 二进制缺失 → 回退 vanilla")
            engine = "vanilla"
    forced = (forced or "auto").lower()
    if forced in ("vanilla", "tos", "ik", "tosh4"):
        want = {"vanilla": "vanilla", "tos": "tosh", "ik": "ik", "tosh4": "tosh4"}[forced]
        if want != engine:
            notes.append(f"用户指定 → {want}" + ("（纯 CPU AVX2，本机 35B MoE 最快）" if want == "ik" else ""))
            engine = want
            if want == "tosh" and not tosh_ok:
                notes.append("⚠ ToshLLM 二进制缺失")
            if want == "tosh" and arch == "qwen4exp":
                notes.append(f"⚠ {arch}（Qwen4 系）tosh app 不支持（拒载风险）；建议切 tosh4")
            if want == "tosh4" and not tosh4_ok:
                notes.append(f"⚠ tosh4 独立引擎二进制缺失（{TOSH4_BIN}）")
            if want == "ik" and not os.path.exists(IK_BIN):
                notes.append(f"⚠ ik 二进制缺失（{IK_BIN}）")
    binary = binary_for(engine)
    if st.get("mmap_ok") is False:
        notes.append("模型在 NVMe/网络卷：mmap 会失败 → 整读 RAM（需 32GiB）")
    return engine, binary, notes


def binary_for(engine: str) -> str:
    """ik → ik_llama.cpp 纯 CPU；tosh4 → 独立 tosh Metal 引擎；tosh/auto(且 ToshLLM 存在) → ToshLLM app；否则本地最高编号 llama-b*。"""
    if engine == "ik":
        return IK_BIN
    if engine == "tosh4":
        return TOSH4_BIN
    if engine in ("tosh", "auto") and os.path.exists(TOSH_BIN):
        return TOSH_BIN
    return VANILLA_BIN


def engine_binary(engine: str) -> str:
    return binary_for(engine)


# ---------------------------------------------------------------- GUI 预填（每模型自动优化默认值）

# ctx 上限：首选 65536（与用户默认一致），装不下就逐级降
CTX_PREFILL_CANDS = [65536, 32768, 16384, 8192, 4096]


def prefill(st: dict, hw: Hardware, kv_type: str = "q8_0",
            binary: str | None = None) -> dict:
    """每模型自动优化预填值：尽量把模型/专家装进显存（提速），并取装得下的最大 ctx。
    返回面板 key 的 dict，GUI 在模型无持久记录时以它作 *可编辑* 默认值。
    binary = 引擎二进制（可选）：纯 CPU 引擎按无 GPU 口径规划，且 CPU 引擎不发 moe-cache 预填（12-05）。

    社区经验来源（2026-11，RX 6600 8GB VRAM / macOS Metal）：
    - MoE (Qwen3-35B-A3B)：-ngl 999 + --n-cpu-moe 32 + q8_0 KV + fa=on
      → ToshLLM dynamic-moe ~24 T/s；vanilla + -b 4096 -ub 1024 → 8K prefill 222 tok/s
    - dense (Qwen2.5-27B Q4_K_M ~15.7 GiB)：8GB VRAM 装不下 → 纯 CPU，
      32GB RAM budget (72%−2G=21 GiB) 够 ctx=65536 q8_0
    - threads = 物理核数（i5-12400F → 6）比逻辑核更稳
    - MoE 大 ctx 开 flash-attn（省 KV 显存）；dense 小 ctx 交给 auto
    - MoE：-ngl 999；OOM 风险降级为 estimate() 的 oom_risk 提示（用户手动加 --n-cpu-moe N）
    - dense 全显存存得下 → -ngl=全部层数；存不下(cpu_partial) → -ngl=一半
    """
    if binary and not engine_has_gpu_backend(binary):
        hw = no_gpu_hw(hw)
    chosen = None
    for c in CTX_PREFILL_CANDS:
        p = recommend(st, hw, ctx=c, kv_type=kv_type)
        if p.get("level") not in ("warn", "no"):
            chosen = (c, p)
            break
        chosen = (c, p)  # 回退：最小 ctx
    if chosen is None:
        c = CTX_PREFILL_CANDS[-1]
        chosen = (c, recommend(st, hw, ctx=c, kv_type=kv_type))
    c, p = chosen

    # dense 超显存（reject_gpu → 纯 CPU）：显存装不下，但主机内存往往还有余量
    # → 按 RAM 预算（72% − 2g 留白）重挑 ctx：取装得下的最大档，不白丢上下文
    if not st.get("is_moe") and p.get("mode") == "reject_gpu" and hw.has_gpu:
        ram_budget = hw.ram_gb * 0.72 - 2.0
        compute_gb = 0.9 + st.get("total_b", 0) * 0.012
        best = None
        for cand in CTX_PREFILL_CANDS:  # 已降序
            need = st["file_gb"] * 1.03 + _kv_gb(st, cand, kv_type) + compute_gb + 1.0
            if need <= ram_budget:
                best = cand
                break
        if best and best != c:
            c, p = best, recommend(st, hw, ctx=best, kv_type=kv_type)

    # 社区最佳（RX 6600 8GB）：MoE prefill-optimized -b 4096 -ub 1024；dense -b 2048 -ub 512
    _batch, _ubatch = ("4096", "1024") if st.get("is_moe") else ("2048", "512")
    _kv = p.get("kv_type", "q8_0")
    # k8v16 质量档（ToshLLM 调优经验，12-03 借鉴）：GPU 常驻且无 OOM 风险时 V 保 f16
    # （"半内存、成本近零"，质量更高）；OOM 风险场景（35B/GLM 配方等）维持 K=V 同档省显存。
    _k8v16 = hw.has_gpu and not p.get("oom_risk") and p.get("level") in ("ideal", "good")
    pre = {
        "ctx": str(p.get("ctx", c)),
        "cache_type_k": _kv,
        "cache_type_v": "f16" if _k8v16 else _kv,
        "flash_attn": "on",          # 默认 on（11-22 主人定）：MoE 受益大，dense/GPU 有益，纯 CPU 上是 no-op 无害
        "threads": "8",          # 本机 -t8 最优（i5 6P/12T；-t12 超订掉速）
        "batch": _batch,
        "ubatch": _ubatch,
        "cache_ram": "8192",     # 长上下文前缀复用缓存上限（MiB，是上限非预占）
        "agent": "on",
        "jinja": "on",
    }
    # 12-07 纠偏（主人）：--cache-ram 是上下文/prompt KV 缓存池，非 MoE 专家缓存；
    # 专家 arena 由 --dynamic-moe planner 按 RAM 头寸定。2048/8192 干净复测速度无实质差，
    # 故 tosh4 不再特判降档，统一走全局默认 8192（更大 context 缓存池）。
    # MoE 一律 -ngl 999（全层上 GPU）；--n-cpu-moe 由 estimate() 的 oom_risk 提示，
    # 用户需要时手动加进自定义参数框（11-13 定规，不自动注入）
    # 12-03 融合：MoE 规划具体值（ubatch/moe-cache-mib）进入 prefill；
    # ncpu_moe 面板默认 "auto"（build_command 会跳过），建议值仅在信息面板/自定义框提示
    if st.get("is_moe"):
        if p.get("mode") in ("cpu_only", "reject"):
            pre["ngl"] = "0"          # CPU 路线：纯 CPU 引擎或显存/RAM 拒载 → 全 CPU
        else:
            pre["ngl"] = "999"
        pre["ncpu_moe"] = "auto"
        if "ubatch_recommended" in p:
            pre["ubatch"] = str(p["ubatch_recommended"])
        if p.get("moe_cache_mib_recommended", 0) > 0:
            pre["moe_cache_mib"] = str(p["moe_cache_mib_recommended"])
    else:
        ngl = p.get("n_gpu_layers", 0)
        if ngl > 0:
            pre["ngl"] = str(ngl)          # 全层进显存
        elif ngl == -1:
            # cpu_partial：用 estimate 实算的具体层数（按 VRAM 预算含 MTP 预留），
            # 缺省才回退旧的 layers//2（12-03 前行为）
            pre["ngl"] = str(p.get("ngl_partial") or int(st.get("layers", 0) // 2))
        else:
            pre["ngl"] = "0"              # reject / cpu_only：全 CPU
    # qwen4exp / MTP draft 预填（12-05 主人定规）：
    # 本机实测 65K ctx：无 MTP 稳态 10.0 t/s > MTP(n-max1, 接受率 0.75-0.82) 7.3 t/s
    # —— 长 ctx 下 verify 块重扫整段 KV，收益填不平成本（Windows 亦同，12-05 主人复测）。
    # → 默认不自动配 MTP；同目录 draft 仅提示，手动开（n-max 1 最优工况）
    if st.get("arch") == "qwen4exp":
        _draft = suggest_mtp_draft(st)
        if _draft:
            pre["hint_mtp"] = (f"同目录有独立 MTP draft（{os.path.basename(_draft)}）。"
                               f"本机 65K ctx 实测 MTP 反而更慢（7.3 vs 无 MTP 10.0 t/s，接受率 0.75）→ 默认关；"
                               f"短 ctx 或想试再手动开（spec_type=MTP + spec_draft_model + n-max 1）")
    return pre


if __name__ == "__main__":
    import gguf_fast, os, glob
    M = "/Volumes/CT/models"
    hw = detect_hardware()
    tosh_ok = os.path.exists(TOSH_BIN)
    print(f"HW: {hw.cpu_brand} | {hw.ram_gb:.0f}GiB | "
          f"{hw.physical_cores}C/{hw.logical_cores}T | Metal计算={hw.metal_compute} | GPUs: "
          + (", ".join(f"{g['name']} {g['vram_gb']}GiB{'(iGPU)' if g['integrated'] else ''}"
                       for g in hw.gpus) or "none"))
    print(f"Engines: vanilla={'OK' if os.path.exists(VANILLA_BIN) else '缺失'} ({os.path.basename(os.path.dirname(VANILLA_BIN))}) "
          f"tosh={'OK' if tosh_ok else '缺失'}")
    for p in sorted(glob.glob(M + "/*.gguf")):
        if "mmproj" in p or "clip" in p or "whisper" in p.lower():
            continue
        h = gguf_fast.parse_gguf_header(p)
        st = model_stats(h)
        plan = recommend(st, hw)
        engine, bin_path, eng_notes = pick_engine(st, hw)
        p = {"threads": "auto", "temp": "0.8", "top_p": "0.95",
             "top_k": "40", "flash_attn": "on", "dynamic_moe": "off"}
        cmd = build_command(st, hw, plan, bin_path, params=p)
        print(f"\n== {st['name']}  ({st['total_b']:.0f}B"
              + (f" MoE act={st['active_b']:.0f} exp={st['expert_count']}" if st["is_moe"] else " dense")
              + f")  engine={engine}")
        print(f"   {'; '.join(eng_notes)}")
        print(f"   mode={plan['mode']} level={plan['level']} ctx={plan['ctx']} kv={plan['kv_type']}")
        print(f"   ngl={plan.get('n_gpu_layers')} ncmoe={plan.get('n_cpu_moe')} "
              f"vram_need={plan.get('vram_need_gb')} ram_need={plan.get('ram_need_gb')}")
        print(f"   {plan.get('speed', '')}")
        if plan["warnings"]:
            print("   ! " + "; ".join(plan["warnings"]))
        print("   CMD: " + " ".join(cmd))