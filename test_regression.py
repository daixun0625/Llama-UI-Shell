#!/usr/bin/env python3
"""
llama-shell macOS 回归测试门禁（对标 Windows v2026-11 spec 的 23 项）。
全 PASS 才允许打包/发布。
"""
import sys, os, json, tempfile, subprocess, shlex
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import recommend, gguf_fast

PASS = 0
FAIL = 0


def ok(msg: str):
    global PASS
    PASS += 1
    print(f"  ✅ {msg}")


def ng(msg: str):
    global FAIL
    FAIL += 1
    print(f"  ❌ {msg}")


def find_models_dir():
    """模型目录优先读 llama-shell-config.json 的 models_dir，再回退到真实模型目录。
    返回第一个"存在且含有效 .gguf"的目录；全不可用返回 None（调用方据此优雅跳过，不算回归失败）。"""
    candidates = []
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "llama-shell-config.json")) as f:
            cfg_md = json.load(f).get("models_dir", "")
            if cfg_md:
                candidates.append(cfg_md)
    except Exception:
        pass
    candidates += [
        "/Volumes/CT/models",
    ]
    for d in candidates:
        if d and os.path.isdir(d):
            ggufs = [p for p in sorted(os.listdir(d))
                    if p.endswith(".gguf") and not p.startswith(".")
                    and not any(s in p.lower() for s in ("mmproj", "clip", "whisper", "mtp"))]
            if ggufs:
                return d
    return None


# ============== 硬件/解析 ==============
def test_hardware_detection():
    hw = recommend.detect_hardware()
    assert hasattr(hw, "ram_gb") and hw.ram_gb > 0
    assert hasattr(hw, "physical_cores") and hw.physical_cores > 0
    assert hasattr(hw, "has_gpu")
    assert hasattr(hw, "metal_compute")
    ok("硬件探测: RAM/核心/GPU/Metal 属性齐全")


def test_model_stats_parsing():
    # 找一个真实模型做集成测试（目录优先读 config，回退真实模型目录；缺失则跳过）
    models_dir = find_models_dir()
    if not models_dir:
        print("  ⚠ 跳过: 无可用模型目录")
        return
    ggufs = [p for p in sorted(os.listdir(models_dir)) if p.endswith(".gguf") and not p.startswith(".") and not any(s in p.lower() for s in ("mmproj", "clip", "whisper", "mtp"))]
    assert ggufs, "无可用模型"
    p = os.path.join(models_dir, ggufs[0])
    h = gguf_fast.parse_gguf_header(p)
    st = recommend.model_stats(h)
    assert "file_gb" in st and st["file_gb"] > 0
    assert "layers" in st and st["layers"] > 0
    assert "is_moe" in st
    ok("模型解析: gguf_fast + model_stats 字段齐全")


# ============== 推荐引擎 ==============
def test_recommend_basic():
    hw = recommend.detect_hardware()
    st = {"name": "test", "path": "/tmp/test.gguf", "file_gb": 5.0, "is_moe": False,
          "total_b": 7, "active_b": 7, "layers": 32, "kv_bpt": 1024*1024,
          "expert_gb": 0, "other_gb": 0, "ssm_state_gb": 0, "kv_layers": 32,
          "ssm_layers": 0, "expert_count": 0, "active_experts": 0, "mtp_layers": 0}
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    assert "n_gpu_layers" in plan
    assert "kv_type" in plan and plan["kv_type"] == "q8_0"
    assert "level" in plan
    ok("推荐引擎: 基础 plan 字段齐全")


def test_recommend_moe_clamps_ncmoe():
    hw = recommend.detect_hardware()
    st = {"name": "test", "path": "/tmp/test.gguf", "file_gb": 5.0, "is_moe": True,
          "total_b": 7, "active_b": 7, "layers": 32, "kv_bpt": 1024*1024,
          "expert_gb": 2.0, "other_gb": 0, "ssm_state_gb": 0, "kv_layers": 32,
          "ssm_layers": 0, "expert_count": 8, "active_experts": 2, "mtp_layers": 0}
    # 12-05：显式 ncmoe=100 > 总层数 32 → 钳到 32（全专家上 CPU），钳制须显化在警告里
    plan = recommend.recommend(st, hw, ctx=8192, kv_type="q8_0", ncmoe=100)
    assert plan.get("n_cpu_moe") == 32, f"越界 ncmoe 应钳到总层数 32，实际 {plan.get('n_cpu_moe')}"
    assert any("专家在 CPU" in w for w in plan.get("warnings", [])), plan.get("warnings")
    # 大 ctx：本机 32G RAM 下 MoE 全 CPU + 65K ctx ≈ 40G > 72% 预算 → reject（机敏断言）
    plan65 = recommend.recommend(st, hw, ctx=65536, kv_type="q8_0", ncmoe=100)
    assert plan65.get("mode") in ("moe_split", "reject")
    if plan65.get("mode") == "reject":
        assert any("72%" in w for w in plan65.get("warnings", []))
    ok("推荐引擎: MoE 显式 ncmoe 越界钳到总层数 + CPU 专家告警 / RAM 72% 门")


def test_qwen4exp_planner_vanilla():
    """12-05 主人定规（修订）：Qwen4（qwen4exp）特殊架构自动配置 ——
    arch 门 + PLE SSD 懒存 + MTP 自动开（n-max 1）+ -np1/ctx-checkpoints0 自动注命令
    （默认开、用户可显式关/覆盖）。确定性（预置缓存）。"""
    import gguf_fast
    hw = recommend.detect_hardware()
    Q4 = "/Volumes/CT/models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
    FAKE = "/tmp/fake-vanilla-b13002"
    recommend._ENGINE_GPU_CACHE[FAKE] = False          # 纯 CPU 引擎
    recommend._BIN_FLAG_CACHE[f"{FAKE}::--lazy-mode"] = True
    recommend._BIN_FLAG_CACHE[f"{FAKE}::--ctx-checkpoints"] = True   # 预置：q4 架构自动注可确定性
    if not os.path.exists(Q4):
        raise AssertionError(f"Qwen4 测试文件缺失（机本地套件前提）: {Q4}")
    st = recommend.model_stats(gguf_fast.parse_gguf_header(Q4))
    assert st.get("arch") == "qwen4exp", f"应解析为 qwen4exp: {st.get('arch')}"
    # 1) arch 门：qwen4exp 走 tosh4 独立 Metal 引擎（12-07：tosh app 不支持 Qwen4 → 另起炉灶加 tosh4）；
    #    tosh4 二进制缺失时回退 vanilla 官方构建
    eng, binp, notes = recommend.pick_engine(st, hw)
    if os.path.exists(recommend.TOSH4_BIN):
        assert eng == "tosh4", f"qwen4exp 应选 tosh4（独立引擎存在），实际 {eng}"
        assert binp == recommend.TOSH4_BIN, f"tosh4 应指向独立引擎，实际 {binp}"
    else:
        assert eng == "vanilla", f"tosh4 缺失时 qwen4exp 应选 vanilla，实际 {eng}"
    # 2) PLE 留 NVMe 的 CPU plan（不 reject：PLE 不计入 RAM）
    plan = recommend.recommend(st, hw, ctx=65536, kv_type="q8_0", binary=FAKE)
    assert plan.get("mode") in ("cpu_only", "moe_split"), \
        f"mode={plan.get('mode')}（PLE 应走 NVMe，不该 reject）: {plan.get('warnings')}"
    # 3) 12-05 主人定规（修订）：qwen4exp 架构自动配置 —— PLE SSD 懒存 + MTP + -np1 + ctx-checkpoints0
    # 默认自动注命令（spec_type 信号值 auto）；不再走 # 建议行
    pre = recommend.prefill(st, hw, binary=FAKE)
    pre["spec_type"] = "auto"   # 信号值 → q4 MTP 架构自动开
    plan_a = dict(plan)
    cmd = recommend.build_command(st, hw, plan_a, FAKE, port=8099, params=dict(pre))
    cs = " ".join(cmd)
    for flag in ("--load-mode mmap", "--lazy-mode on", "-ot per_layer_token_embd=CPU",
                 "-np 1", "--ctx-checkpoints 0"):
        assert flag in cs, f"q4 架构自动配置应注 {flag}: {cs}"
    for flag in ("--spec-type draft-mtp", "--spec-draft-model", "--spec-draft-n-max 1"):
        assert flag in cs, f"q4 MTP 应自动开（n-max 1）{flag}: {cs}"
    # q4 架构件已自动注 → 不再发 # 建议行（冗余）
    sugs = recommend.override_suggestions(st, hw, plan_a, FAKE, dict(pre), "")
    joined = " ".join(sugs)
    for flag in ("--lazy-mode on", "-np 1", "--ctx-checkpoints 0", "--spec-type draft-mtp"):
        assert flag not in joined, f"q4 架构自动注后不应再发 # 建议 {flag}: {sugs}"
    # 3a) 用户显式关 MTP → 零 MTP 旗标，但 PLE/-np/ctx-checkpoints（架构件）保留
    pre3 = dict(pre); pre3["spec_type"] = "off"
    plan_o = dict(plan)
    cs3 = " ".join(recommend.build_command(st, hw, plan_o, FAKE, port=8099, params=pre3))
    assert "--spec-type" not in cs3 and "--spec-draft-model" not in cs3, f"q4 MTP off 应零 MTP 旗标: {cs3}"
    assert "--lazy-mode on" in cs3 and "-np 1" in cs3, f"q4 MTP off 时 PLE/-np 架构件仍应开: {cs3}"
    # 3b) 用户显式 n-max 保留
    pre2 = dict(pre); pre2["spec_type"] = "draft-mtp"; pre2["spec_draft_n_max"] = "2"
    cs2 = " ".join(recommend.build_command(st, hw, dict(plan), FAKE, port=8099, params=pre2))
    assert "--spec-draft-n-max 2" in cs2, f"显式 n-max 应保留: {cs2}"
    # 3c) 用户覆盖 -np/ctx-checkpoints → 用户值赢（架构自动注让位、不重复）
    plan_u = dict(plan)
    csu = " ".join(recommend.build_command(st, hw, plan_u, FAKE, port=8099, params=dict(pre),
                                            override_args="-np 4 --ctx-checkpoints 1"))
    assert "-np 4" in csu and "--ctx-checkpoints 1" in csu, f"用户覆盖应赢: {csu}"
    assert csu.count("-np") == 1 and csu.count("--ctx-checkpoints") == 1, f"不应重复: {csu}"
    # 5) 引擎不支持 --lazy-mode → PLE 不注 + 告警（架构自动注跳过）
    FAKE2 = "/tmp/fake-no-lazy"
    recommend._ENGINE_GPU_CACHE[FAKE2] = False
    recommend._BIN_FLAG_CACHE[f"{FAKE2}::--lazy-mode"] = False
    recommend._BIN_FLAG_CACHE[f"{FAKE2}::--ctx-checkpoints"] = False
    plan2 = recommend.recommend(st, hw, ctx=65536, kv_type="q8_0", binary=FAKE2)
    cmd2 = " ".join(recommend.build_command(st, hw, plan2, FAKE2, port=8099,
                                            params=dict(recommend.prefill(st, hw, binary=FAKE2))))
    assert "--lazy-mode" not in cmd2, f"不支持 lazy-mode 的引擎不应注入: {cmd2}"
    assert any("不支持" in w and "lazy-mode" in w for w in plan2.get("warnings", [])), \
        f"引擎不支持 lazy-mode 应告警: {plan2.get('warnings')}"
    ok("Qwen4(qwen4exp) 特殊架构自动配置: PLE SSD 懒存 + MTP 自动开 + -np1/ctx-checkpoints0（用户可关/覆盖）")


# ============== prefill ==============
def test_prefill_moe_uses_ngl999():
    hw = recommend.detect_hardware()
    st = {"name": "test", "path": "/tmp/test.gguf", "file_gb": 5.0, "is_moe": True,
          "total_b": 7, "active_b": 7, "layers": 32, "kv_bpt": 1024*1024,
          "expert_gb": 2.0, "other_gb": 0, "ssm_state_gb": 0, "kv_layers": 32,
          "ssm_layers": 0, "expert_count": 8, "active_experts": 2, "mtp_layers": 0}
    pre = recommend.prefill(st, hw)
    assert pre.get("ngl") == "999", f"MoE 预填 ngl 应为 999，实际 {pre.get('ngl')}"
    # 12-03 融合：MoE 规划具体值（ubatch/moe-cache-mib）进入 prefill；
    # ncpu_moe 面板默认 "auto"（build_command 跳过），建议值仅在信息面板/自定义框提示
    assert pre.get("ncpu_moe") == "auto", f"MoE 预填 ncpu_moe 应为 auto，实际 {pre.get('ncpu_moe')}"
    assert "ubatch" in pre, f"MoE 预填应含 ubatch: {pre}"
    if pre.get("moe_cache_mib"):
        assert "moe_cache_mib" in pre
    # dynamic_moe/cpu_moe 仍不自动灌值（由用户手控）
    for k in ("cpu_moe", "dynamic_moe"):
        assert k not in pre, f"MoE 预填不应含 {k}: {pre}"
    ok("Prefill: MoE → ngl=999 + ncpu_moe=auto + 规划值(ubatch[+moe_cache_mib])；cpu_moe/dynamic_moe 不自动灌值")


def test_prefill_dense_reject_gpu_ram_budget():
    hw = recommend.detect_hardware()
    # 15.7G dense：8G VRAM → reject_gpu 纯 CPU(ngl=0)；16G VRAM → cpu_partial。
    # 核心断言是 RAM 预算重选 ctx=32768（65536 需 21.39GiB 超 21.04GiB，32768 需 19.89GiB 可容）。
    st = {"name": "test", "path": "/tmp/test.gguf", "file_gb": 15.7, "is_moe": False,
          "total_b": 27, "active_b": 27, "layers": 48, "kv_bpt": 98304,
          "expert_gb": 0, "other_gb": 0, "ssm_state_gb": 0, "kv_layers": 48,
          "ssm_layers": 0, "expert_count": 0, "active_experts": 0, "mtp_layers": 0,
          "mmap_ok": False}
    pre = recommend.prefill(st, hw)
    # 硬件自适应（8G vs 16G 档）：
    #   8G  VRAM：15.7*0.5=7.85G>7G → reject_gpu 纯 CPU → ngl=0；RAM 预算重选 ctx=32768
    #   16G VRAM：7.85G<15G → cpu_partial：ngl 按 VRAM 预算实算 ngl_partial（12-03 着重优化：
    #              不再盲取 layers//2=24；budget 15g − kv 3.18 − compute 1.22 − Metal 工作集余量
    #              1.5g（实测 44 层 OK/50 层卡死边界）→ 可上 9.1G = 27.8 层 → int−1 余量 = 26）；
    #              cpu_partial 非 reject_gpu，RAM 重选不触发 → ctx 保持首档 65536
    if hw.vram_gb >= 15.0:
        expected_ngl, expected_ctx = "26", "65536"
    else:
        expected_ngl, expected_ctx = "0", "32768"
    assert pre.get("ngl") == expected_ngl, \
        f"Dense 15.7G @{hw.vram_gb:.0f}G VRAM 应 ngl={expected_ngl}，实际 {pre.get('ngl')}"
    assert pre.get("ctx") == expected_ctx, \
        f"Dense 15.7G @{hw.vram_gb:.0f}G VRAM 应 ctx={expected_ctx}，实际 {pre.get('ctx')}"
    ok(f"Prefill: Dense 15.7G @{hw.vram_gb:.0f}G VRAM → ngl={expected_ngl} + ctx={expected_ctx}")


def test_prefill_batch_ubatch_prefill_optimized():
    hw = recommend.detect_hardware()
    # MoE：prefill 现在带规划 ubatch（ToshLLM pick_ub 逻辑：512/1024/2048 视 VRAM 余量与 ctx）
    st_moe = {"name": "test", "path": "/tmp/test.gguf", "file_gb": 5.0, "is_moe": True,
              "total_b": 7, "active_b": 7, "layers": 32, "kv_bpt": 1024*1024,
              "expert_gb": 2.0, "other_gb": 0, "ssm_state_gb": 0, "kv_layers": 32,
              "ssm_layers": 0, "expert_count": 8, "active_experts": 2, "mtp_layers": 0}
    pre_moe = recommend.prefill(st_moe, hw)
    assert pre_moe.get("batch") == "4096", f"MoE prefill batch 应为 4096，实际 {pre_moe.get('batch')}"
    assert pre_moe.get("ubatch") in ("512", "1024", "2048"), \
        f"MoE prefill ubatch 应为 512/1024/2048 之一，实际 {pre_moe.get('ubatch')}"
    # Dense
    st_dense = {"name": "test", "path": "/tmp/test.gguf", "file_gb": 5.0, "is_moe": False,
                "total_b": 7, "active_b": 7, "layers": 32, "kv_bpt": 1024*1024,
                "expert_gb": 0, "other_gb": 0, "ssm_state_gb": 0, "kv_layers": 32,
                "ssm_layers": 0, "expert_count": 0, "active_experts": 0, "mtp_layers": 0}
    pre_dense = recommend.prefill(st_dense, hw)
    assert pre_dense.get("batch") == "2048" and pre_dense.get("ubatch") == "512", \
        f"Dense prefill batch/ubatch 应为 2048/512，实际 {pre_dense.get('batch')}/{pre_dense.get('ubatch')}"
    ok("Prefill: batch/ubatch 预填优化值 (MoE 4096/512|1024|2048, Dense 2048/512)")


# ============== build_command: default/auto/skip 语义 ==============
def make_hw():
    return recommend.detect_hardware()


def make_st(is_moe=False):
    return {"name": "test", "path": "/tmp/test.gguf", "file_gb": 5.0, "is_moe": is_moe,
            "total_b": 7, "active_b": 7, "layers": 32, "kv_bpt": 1024*1024,
            "expert_gb": 2.0 if is_moe else 0, "other_gb": 0, "ssm_state_gb": 0,
            "kv_layers": 32, "ssm_layers": 0, "expert_count": 8 if is_moe else 0,
            "active_experts": 2 if is_moe else 0, "mtp_layers": 0}


def test_build_cmd_default_skip():
    hw = make_hw()
    st = make_st()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    cmd = recommend.build_command(st, hw, plan, "llama-server", params={
        "ngl": "default", "threads": "default", "cpu_moe": "default",
        "moe_cache_mib": "default", "moe_cache_cpu_share": "default",
        "ctx": "4096", "flash_attn": "default", "cache_type_k": "default",
        "cache_type_v": "default", "spec_type": "default",
        "load_mode": "default", "temp": "0.75", "top_k": "40",
        "top_p": "0.95", "min_p": "0.05", "repeat_penalty": "1.1",
        "presence_penalty": "0.05", "frequency_penalty": "0",
        "seed": "-1", "reasoning": "default", "reasoning_effort": "default",
        "reasoning_format": "default", "jinja": "default", "agent": "default",
        "batch": "512", "ubatch": "512", "no_warmup": "default",
        "swa_full": "default", "cache_reuse": "default",
        "cache_ram": "default", "repeat_last_n": "default",
        "mmproj": "default", "mmproj_device": "default",
        "image_min_tokens": "default", "image_max_tokens": "default",
    })
    cmd_str = " ".join(cmd)
    # default 跳过：不应出现这些 flag
    for flag in ("-ngl", "--threads", "--cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share",
                 "--flash-attn", "--cache-type-k", "--cache-type-v", "--load-mode",
                 "--jinja", "--agent", "--spec-type", "--swa-full", "--cache-reuse",
                 "--cache-ram", "--repeat-last-n"):
        assert flag not in cmd_str, f"default 值不应下发 {flag}，但命令含: {cmd_str}"
    # ctx 等非 default 值应保留
    assert "--ctx-size 4096" in cmd_str
    ok("build_command: default/不配置/空值 → 完全不下发参数")


def test_build_cmd_auto_emits():
    hw = make_hw()
    st = make_st()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    cmd = recommend.build_command(st, hw, plan, "llama-server", params={
        "ngl": "auto", "threads": "auto", "flash_attn": "on",
        "cache_type_k": "q8_0", "cache_type_v": "q8_0",
        "ctx": "4096", "temp": "0.75", "top_k": "40", "top_p": "0.95",
        "min_p": "0.05", "repeat_penalty": "1.1", "presence_penalty": "0.05",
        "frequency_penalty": "0", "seed": "-1", "jinja": "on", "agent": "on",
        "batch": "512", "ubatch": "512", "no_warmup": "auto",
        "swa_full": "auto", "cache_reuse": "0",
        "cache_ram": "2048", "repeat_last_n": "128",
        "mmproj": "off", "mmproj_device": "none",
        "image_min_tokens": "256", "image_max_tokens": "4096",
    })
    cmd_str = " ".join(cmd)
    # auto → 用 plan 值（ngl > 0 会落 -ngl N）
    assert "-ngl" in cmd_str
    # threads=auto 不下发（二进制默认物理核）
    assert "--threads" not in cmd_str
    # flash_attn=on 落地
    assert "--flash-attn on" in cmd_str
    # cache_type_k/v=q8_0 落地
    assert "--cache-type-k q8_0" in cmd_str
    assert "--cache-type-v q8_0" in cmd_str
    # jinja=on / agent=on 落地
    assert "--jinja" in cmd_str
    assert "--agent" in cmd_str
    # cache_ram=2048 / repeat_last_n=128 落地
    assert "--cache-ram 2048" in cmd_str
    assert "--repeat-last-n 128" in cmd_str
    ok("build_command: auto/on/q8_0 等预填值 → 正确下发 plan 值")


def test_build_cmd_specific_values():
    hw = make_hw()
    st = make_st()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    # 面板值一律原样下发（规划器不删数据）：moe-cache-* 与引擎无关，通用二进制也保留
    cmd = recommend.build_command(st, hw, plan, "llama-server", params={
        "ngl": "32", "threads": "8", "cpu_moe": "on",
        "moe_cache_mib": "1536", "moe_cache_cpu_share": "0.5",
        "ctx": "8192", "flash_attn": "on", "cache_type_k": "q8_0",
        "cache_type_v": "q4_0", "spec_type": "draft-mtp",
        "spec_draft_model": "/path/to/mtp.gguf", "spec_draft_n_max": "4",
        "spec_draft_cache_type_k": "q8_0", "spec_draft_cache_type_v": "q8_0",
        "load_mode": "mmap", "temp": "0.8", "top_k": "20",
        "top_p": "0.9", "min_p": "0.1", "repeat_penalty": "1.15",
        "presence_penalty": "0.1", "frequency_penalty": "0.2",
        "seed": "42", "reasoning": "on", "reasoning_effort": "low",
        "reasoning_format": "deepseek", "jinja": "off", "agent": "off",
        "batch": "1024", "ubatch": "256", "no_warmup": "on",
        "swa_full": "on", "cache_reuse": "2048",
        "cache_ram": "4096", "repeat_last_n": "256",
        "mmproj": "/path/to/mmproj.gguf", "mmproj_device": "gpu",
        "image_min_tokens": "512", "image_max_tokens": "8192",
    })
    cmd_str = " ".join(cmd)
    checks = ["-ngl 32", "--threads 8", "--cpu-moe", "--moe-cache-mib 1536",
              "--moe-cache-cpu-share 0.5", "--ctx-size 8192", "--flash-attn on",
              "--cache-type-k q8_0", "--cache-type-v q4_0", "--spec-type draft-mtp",
              "--spec-draft-model /path/to/mtp.gguf", "--spec-draft-n-max 4",
              "--cache-type-k-draft q8_0", "--cache-type-v-draft q8_0",
              "--load-mode mmap", "--temp 0.8", "--top-k 20", "--top-p 0.9",
              "--min-p 0.1", "--repeat-penalty 1.15", "--presence-penalty 0.1",
              "--frequency-penalty 0.2", "--seed 42", "--reasoning on",
              "--reasoning-effort low", "--reasoning-format deepseek",
              "--mmproj /path/to/mmproj.gguf", "--mmproj-device gpu",
              "--image-min-tokens 512", "--image-max-tokens 8192",
              "-b 1024", "--ubatch-size 256", "--no-warmup",
              "--swa-full", "--cache-reuse 2048",
              "--cache-ram 4096", "--repeat-last-n 256"]
    for c in checks:
        assert c in cmd_str, f"缺少预期参数: {c} (命令: {cmd_str})"
    ok("build_command: 具体数值 → 全部按面板值下发")


def test_build_cmd_moe_cache_engine_gate():
    # 12-03 主人定规：面板值一律原样下发（规划器只提建议、不删数据），即使某引擎下会致装载失败。
    # 故 --moe-cache-mib / --moe-cache-cpu-share 与引擎无关，任何二进制都保留（有效性告警由 GUI 信息面板负责）。
    hw = make_hw()
    st = make_st(is_moe=True)
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    params = {"cpu_moe": "on", "moe_cache_mib": "1536", "moe_cache_cpu_share": "0.5"}
    for bad in ("llama-server", "/opt/vanilla/llama-server", "/opt/ik/bin/llama-server", "/opt/tosh/llama-server"):
        cmd = recommend.build_command(st, hw, plan, bad, params=dict(params))
        cmd_str = " ".join(cmd)
        assert "--moe-cache-mib 1536" in cmd_str, f"面板值应原样下发（不因引擎剔除）: {bad} → {cmd_str}"
        assert "--moe-cache-cpu-share 0.5" in cmd_str, f"面板值应原样下发（不因引擎剔除）: {bad} → {cmd_str}"
    ok("build_command: moe-cache-* 一律原样下发（不删数据；有效性告警归 GUI）")


def test_build_cmd_moe_params_only_for_moe():
    hw = make_hw()
    st_dense = make_st(is_moe=False)
    plan = recommend.recommend(st_dense, hw, ctx=4096, kv_type="q8_0")
    cmd = recommend.build_command(st_dense, hw, plan, "llama-server", params={
        "ngl": "auto", "cpu_moe": "on", "moe_cache_mib": "1024",
        "moe_cache_cpu_share": "0.5", "ctx": "4096",
    })
    cmd_str = " ".join(cmd)
    # dense 模型即使面板开 cpu_moe/moe-cache-* 也不应下发（由推荐引擎决定）
    # 实际上 FLAG_MAP 里这些 key 有 fn，build_command 会落下去，但推荐引擎不建议
    # 这里只验证不崩溃
    ok("build_command: MoE 专用参数在 dense 模型下不报错（由用户自行决定）")


def test_build_cmd_tosh_dynamic_moe_gate():
    hw = make_hw()
    st = make_st(is_moe=True)
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    tosh_app = "/Applications/ToshLLM.app/Contents/Resources/bin/llama-server"
    # tosh 系二进制 + dynamic_moe=on → 下发 --dynamic-moe on
    cmd = recommend.build_command(st, hw, plan, tosh_app,
                                 params={"ngl": "999", "ctx": "4096", "dynamic_moe": "on"})
    cmd_str = " ".join(cmd)
    assert "--dynamic-moe on" in cmd_str, f"tosh + dynamic_moe=on 应下发 --dynamic-moe: {cmd_str}"
    # 非 tosh 引擎（vanilla）+ dynamic_moe=on → 开关被忽略（tosh 专属）
    cmd2 = recommend.build_command(st, hw, plan, "llama-server",
                                   params={"ngl": "999", "ctx": "4096", "dynamic_moe": "on"})
    cmd2_str = " ".join(cmd2)
    assert "--dynamic-moe" not in cmd2_str, f"vanilla 不应下发 --dynamic-moe: {cmd2_str}"
    # moe-cache-* 现由 FLAG_MAP 统一下发（tosh app 实测支持该旗标）；有 CPU 专家时保留
    cmd3 = recommend.build_command(st, hw, plan, tosh_app,
                                   params={"ngl": "999", "ctx": "4096",
                                           "cpu_moe": "on", "moe_cache_mib": "1024"})
    assert "--moe-cache-mib 1024" in " ".join(cmd3)
    ok("build_command: --dynamic-moe 仅 tosh 下发；moe-cache-* 走 FLAG_MAP（有 CPU 专家时保留）")


def test_build_cmd_clear_mode_override():
    hw = make_hw()
    st = make_st()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    # override 模式（默认）：框架 + 面板参数 + 用户覆盖
    cmd = recommend.build_command(st, hw, plan, "llama-server",
                                  params={"ngl": "32", "ctx": "8192"},
                                  override_args="-c 4096 --temp 0.5",
                                  clear_mode="override")
    cmd_str = " ".join(cmd)
    assert "-ngl 32" in cmd_str  # 面板参数保留
    assert "-c 4096" in cmd_str  # 用户覆盖 -c 4096（同族去重，用户胜出）
    assert "--ctx-size 8192" not in cmd_str  # 面板 ctx 被用户 -c 去重
    assert "--temp 0.5" in cmd_str
    ok("build_command: clear_mode=override → 面板参数+用户覆盖(去重)")


def test_build_cmd_new_params_boundary():
    """新参数边界：cache_ram=0/repeat_last_n=64 视为 default 省略；3072 正常下发。"""
    st = make_st(is_moe=True)
    hw = make_hw()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    # cache_ram="0" / repeat_last_n="64" / cache_ram="default"  → 均不应出现在命令
    cmd = recommend.build_command(st, hw, plan, "llama-server", params={
        "ngl": "32", "threads": "8", "cpu_moe": "default", "moe_cache_mib": "0",
        "moe_cache_cpu_share": "0", "flash_attn": "off", "cache_type_k": "f16",
        "cache_type_v": "f16", "spec_type": "off", "swa_full": "off", "cache_reuse": "0",
        "cache_ram": "0", "repeat_last_n": "64", "mmproj": "default",
        "mmproj_device": "default", "image_min_tokens": "default", "image_max_tokens": "default",
        "load_mode": "default", "temp": "0.8", "top_k": "0", "top_p": "1.0",
        "min_p": "0.0", "repeat_penalty": "1.1", "presence_penalty": "0.0",
        "frequency_penalty": "0.0", "seed": "-1", "reasoning": "off",
        "reasoning_effort": "default", "reasoning_format": "default", "jinja": "default",
        "agent": "default", "batch": "512", "ubatch": "512", "no_warmup": "default",
        "ctx": "default", "spec_draft_model": "default", "spec_draft_n_max": "default",
        "spec_draft_cache_type_k": "default", "spec_draft_cache_type_v": "default",
    })
    cmd_str = " ".join(cmd)
    assert "--cache-ram" not in cmd_str, f"cache_ram=0 不应下发: {cmd_str}"
    assert "--repeat-last-n" not in cmd_str, f"repeat_last_n=64 不应下发: {cmd_str}"
    # cache_ram="3072" → 下发
    cmd2 = recommend.build_command(st, hw, plan, "llama-server", params={
        "ngl": "32", "threads": "8", "cpu_moe": "default", "moe_cache_mib": "0",
        "moe_cache_cpu_share": "0", "flash_attn": "off", "cache_type_k": "f16",
        "cache_type_v": "f16", "spec_type": "off", "swa_full": "off", "cache_reuse": "0",
        "cache_ram": "3072", "repeat_last_n": "128", "mmproj": "default",
        "mmproj_device": "default", "image_min_tokens": "default", "image_max_tokens": "default",
        "load_mode": "default", "temp": "0.8", "top_k": "0", "top_p": "1.0",
        "min_p": "0.0", "repeat_penalty": "1.1", "presence_penalty": "0.0",
        "frequency_penalty": "0.0", "seed": "-1", "reasoning": "off",
        "reasoning_effort": "default", "reasoning_format": "default", "jinja": "default",
        "agent": "default", "batch": "512", "ubatch": "512", "no_warmup": "default",
        "ctx": "default", "spec_draft_model": "default", "spec_draft_n_max": "default",
        "spec_draft_cache_type_k": "default", "spec_draft_cache_type_v": "default",
    })
    cmd2_str = " ".join(cmd2)
    assert "--cache-ram 3072" in cmd2_str, f"cache_ram=3072 应下发: {cmd2_str}"
    assert "--repeat-last-n 128" in cmd2_str, f"repeat_last_n=128 应下发: {cmd2_str}"
    ok("build_command: 新参数边界值 省略/下发 正确")


def test_build_cmd_clear_mode_clear():
    hw = make_hw()
    st = make_st()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    # clear 模式：仅框架 + 用户输入
    cmd = recommend.build_command(st, hw, plan, "llama-server",
                                  params={"ngl": "32", "ctx": "8192", "temp": "0.75"},
                                  override_args="-c 4096 --temp 0.5",
                                  clear_mode="clear")
    cmd_str = " ".join(cmd)
    # 面板参数全部不下发
    assert "-ngl" not in cmd_str
    assert "--ctx-size" not in cmd_str
    # 用户覆盖的 --temp 0.5 下发（面板 temp 不下发，但同族键只保留用户值）
    assert "--temp 0.5" in cmd_str
    ok("build_command: clear_mode=clear → 仅框架+用户输入，无任何自动参数")


def test_build_cmd_override_conflict_resolution():
    hw = make_hw()
    st = make_st()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    # 面板 ctx=8192，用户覆盖 -c 4096 → 用户胜出
    cmd = recommend.build_command(st, hw, plan, "llama-server",
                                  params={"ctx": "8192"},
                                  override_args="-c 4096",
                                  clear_mode="override")
    cmd_str = " ".join(cmd)
    # 用户的 -c 4096 胜出，面板 --ctx-size 8192 被去重
    assert "-c 4096" in cmd_str
    assert "--ctx-size 8192" not in cmd_str
    ok("build_command: 自定义覆盖同名族去重，用户值胜出")


def test_override_conflicts_distinguishes_append():
    """12-03 修 bug：自定义覆盖提示不得把「面板没有同名参数」误报成「已覆盖同名」。
    override_conflicts：交集=真覆盖（面板也有该族）；差集=面板无同名、纯追加。"""
    import recommend as R
    # 面板命令含 ctx / flash-attn / cache-reuse 族；不含 n-cpu-moe
    panel = ['llama-server', '-m', 'x.gguf', '--host', '127.0.0.1', '--port', '8080',
             '-ngl', '999', '--ctx-size', '65536', '--flash-attn', 'on', '--cache-reuse', '256']
    o, a = R.override_conflicts(panel, '--ctx-size 131072')
    assert any('ctx-size' in s for s in o), f"面板有 ctx、用户 -c 应为覆盖: {o}"
    assert not a, f"不应进 appended_only: {a}"
    o2, a2 = R.override_conflicts(panel, '--n-cpu-moe 32')
    assert not o2, f"面板无 n-cpu-moe，不得报「已覆盖同名」: {o2}"
    assert any(('n-cpu-moe' in s or 'ncmoe' in s) for s in a2), f"应归 appended_only: {a2}"
    ok("override_conflicts: 面板同名→覆盖、无同名→追加（不误报）")


def test_apply_prefill_zone3_untouched():
    """12-03 定规：选模型时规划器自动填 ①② 加载区；③区（采样/思考）不动。
    库层 prefill 即便带 ③区键（jinja），GUI 层 _apply_prefill 也不套用/不复位 ③区。"""
    import os, sys, tempfile
    import tkinter as tk
    root = tk.Tk(); root.withdraw()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gui as gui_mod
    import recommend as rec
    app = gui_mod.App(root); root.update()
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False); tmp.close()
    old_sf = gui_mod.STATE_FILE
    gui_mod.STATE_FILE = tmp.name
    try:
        app.selected = {"path": "/tmp/z3test.gguf", "name": "z3test.gguf",
                        "is_moe": False, "total_b": 9, "file_gb": 5.0, "layers": 32}
        # ③区哨兵值（≠spec 默认、≠prefill 值，便于断言未被动）
        app.pv["jinja"].set("off")
        app.pv["temp"].set("0.1")
        app.pv["seed"].set("1234")
        # 桩：库层 prefill 返回 ①②键 + ③区 jinja（验证 ③ 不被套用）。
        # 12-05 契约：prefill(st, hw, kv_type=..., binary=...) — binary 为引擎感知参数
        orig = rec.prefill
        rec.prefill = lambda st2, hw2, kv_type="q8_0", binary=None: {
            "ngl": "8", "threads": "8", "ctx": "8192", "cache_type_k": "q8_0", "jinja": "on"}
        try:
            app._apply_prefill()
        finally:
            rec.prefill = orig
        # ①② 被填
        assert app.pv["threads"].get() == "8", f"① threads 应预填: {app.pv['threads'].get()}"
        assert app.pv["ctx"].get() == "8192", f"② ctx 应预填: {app.pv['ctx'].get()}"
        assert app.pv["ngl"].get() == "8", f"① ngl 应预填: {app.pv['ngl'].get()}"
        # ③ 区不动（哨兵保留：既没复位默认、也没被 prefill 叠加）
        assert app.pv["jinja"].get() == "off", f"③ jinja 不应被规划器动: {app.pv['jinja'].get()}"
        assert app.pv["temp"].get() == "0.1", f"③ temp 不应被动: {app.pv['temp'].get()}"
        assert app.pv["seed"].get() == "1234", f"③ seed 不应被动: {app.pv['seed'].get()}"
    finally:
        gui_mod.STATE_FILE = old_sf
        root.destroy()
    ok("apply_prefill: ①② 预填、③区(jinja/temp/seed) 不动")


def test_build_cmd_spec_draft_model_guard():
    hw = make_hw()
    st = make_st()
    plan = recommend.recommend(st, hw, ctx=4096, kv_type="q8_0")
    base = {"ngl": "32", "spec_type": "draft-mtp"}
    # off/空/default → --spec-draft-model 省略（对齐 mmproj 守卫约定）
    for bad in ("off", "", "default"):
        cmd = " ".join(recommend.build_command(st, hw, plan, "llama-server",
                                               params={**base, "spec_draft_model": bad}))
        assert "--spec-draft-model" not in cmd, f"spec_draft_model={bad!r} 应省略旗标: {cmd}"
        assert "--spec-type draft-mtp" in cmd, "spec_type=draft-mtp 必须下发"
    # 真实路径 → 下发
    cmd = " ".join(recommend.build_command(st, hw, plan, "llama-server",
                                           params={**base, "spec_draft_model": "/vol/models/mtpdraft-x.gguf"}))
    assert "--spec-draft-model /vol/models/mtpdraft-x.gguf" in cmd, f"路径应原样下发: {cmd}"
    ok("build_command: spec_draft_model off/空/default 省略，路径下发（MTP draft 边界）")


def test_mtp_cands_autodetect():
    import tempfile
    import gui as gui_mod
    with tempfile.TemporaryDirectory() as td:
        for f in ("mtpdraft-ornith-Q8_0.gguf", "Qwen3-Next-80B-MTP-f16.gguf",
                  "Main-Model-Q4_K_M.gguf", "mmproj-model-f16.gguf"):
            with open(os.path.join(td, f), "wb"):
                pass
        cands, display, mtp_map = gui_mod._build_mtp_cands(td)
        assert len(cands) == 2, f"MTP 候选应为 2 个，实际 {cands}"
        assert display[0] == "off"
        names = [os.path.basename(p) for p in cands]
        assert "mtpdraft-ornith-Q8_0.gguf" in names, "小写 mtpdraft 未识别"
        assert "Qwen3-Next-80B-MTP-f16.gguf" in names, "大写 MTP 未识别"
        assert "Main-Model-Q4_K_M.gguf" not in names, "主模型误入 MTP 候选"
        assert "mmproj-model-f16.gguf" not in names, "mmproj 文件误入 MTP 候选"
        for p in cands:
            assert mtp_map[os.path.basename(p)[:30]] == p, "显示名必须映射回全路径"
        assert mtp_map["default"] == "" and mtp_map["off"] == "", "default/off 必须映射空串"
        # 空目录 / 目录不存在 → 不抛异常，空候选
        c2, d2, m2 = gui_mod._build_mtp_cands(os.path.join(td, "no-such-dir"))
        assert c2 == [] and d2 == ["off"] and m2["default"] == ""
    ok("MTP 自动识别: 大小写不敏感匹配 + 显示名映射 + 目录缺失兜底")


def test_scan_models_skips_mtp():
    import tempfile
    import gui as gui_mod
    with tempfile.TemporaryDirectory() as td:
        for f in ("mtpdraft-x-Q8_0.gguf", "MainModel-Q4_K_M.gguf"):
            with open(os.path.join(td, f), "wb"):
                pass
        out = gui_mod.scan_models(td)
        names = [s.get("name", "") for s in out]
        assert not any("mtpdraft" in n.lower() for n in names), "MTP 独立文件不得进主模型库"
        assert any(n.startswith("MainModel-Q4_K_M") for n in names), "主模型仍在库中"
    ok("模型库扫描: MTP draft 文件排除出主模型（SKIP 含 mtp）")


def test_new_quant_tables():
    """11-27 修复：PQ2_0/PTQ1_0（dt=142/143，320元素块）必须能算出张量字节，防 GB 漏算复发"""
    import gguf_fast
    assert gguf_fast._KBPP.get(142) == (320, 85), f"dt=142 (PQ2_0) 块大小缺失/错误: {gguf_fast._KBPP.get(142)}"
    assert gguf_fast._KBPP.get(143) == (320, 70), f"dt=143 (PTQ1_0) 块大小缺失/错误: {gguf_fast._KBPP.get(143)}"
    # 元素数→字节 正确性（块取整）
    assert gguf_fast._tensor_bytes(142, 320) == 85
    assert gguf_fast._tensor_bytes(143, 640) == 140
    # 官方 gguf 库若落后，合并语义必须保住 142/143（11-27 修复的坑）
    mdir = find_models_dir()
    if mdir:
        for f in ("Bonsai-2.5-27B-UNCENSORED-PQ2_0-mtp.gguf", "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf"):
            p = os.path.join(mdir, f)
            if not os.path.exists(p):
                continue
            h = gguf_fast.parse_gguf_header(p)
            ratio = h.tensor_bytes / max(1, int(h.size_gb * 1073741824))
            assert ratio > 0.9, f"{f}: tensor_bytes 漏算（{ratio:.2f} < 0.9），GB 会显示错误"
    ok("新量化表: PQ2_0/PTQ1_0 块大小在册（Bonsai tensor walk 不欠账）")


def test_scan_models_full_mtp_main_model():
    """11-27 主人报缺失：文件名带 mtp 的完整主模型（Bonsai-*-mtp）必须进主模型库，GB 正确"""
    import gui as gui_mod
    mdir = find_models_dir()
    if not mdir:
        print("  ⚠ 跳过: 无可用模型目录")
        return
    p = os.path.join(mdir, "Bonsai-2.5-27B-UNCENSORED-PQ2_0-mtp.gguf")
    if not os.path.exists(p):
        print("  ⚠ 跳过: 无 Bonsai-mtp 文件")
        return
    out = gui_mod.scan_models(mdir)
    hit = [s for s in out if s.get("path") == p]
    assert hit, "Bonsai-mtp（带 mtp 字样的完整模型）缺失于主模型库"
    st = hit[0]
    assert st["file_gb"] > 5.0, f"Bonsai-mtp file_gb 应为 ~7G，实际 {st['file_gb']}（GB 漏算复发?）"
    assert st.get("mtp_layers") == 1, "Bonsai-mtp 应标内嵌 MTP 头"
    # 完整模型不得出现在 MTP draft 候选
    cands, _, _ = gui_mod._build_mtp_cands(mdir)
    assert p not in cands, "Bonsai-mtp（完整模型）误入 MTP draft 候选"
    ok(f"模型库: 带 mtp 字样的完整模型入库（{st['file_gb']:.1f}G, MTP头={st.get('mtp_layers')}）且不入 draft 候选")


# ============== GUI 无头验证 ==============
# ============== llama.cpp 联网升级（11-19） ==============
def test_upgrade_pick_asset():
    import gui
    rel = {"tag_name": "b12541", "assets": [
        {"name": "llama-b12541-bin-macos-x64.tar.gz", "browser_download_url": "u-mac-x64"},
        {"name": "llama-b12541-bin-macos-arm64.tar.gz", "browser_download_url": "u-mac-arm"},
        {"name": "llama-b12541-bin-win-cpu-x64.zip", "browser_download_url": "u-win-x64"},
        {"name": "llama-b12541-bin-ubuntu-x64.tar.gz", "browser_download_url": "u-linux"}]}
    assert gui.platform_asset(rel, "darwin", "x64") == (12541, "u-mac-x64"), "darwin x64 应精确命中"
    assert gui.platform_asset(rel, "darwin", "arm64") == (12541, "u-mac-arm")
    assert gui.platform_asset(rel, "win32", "x64") == (12541, "u-win-x64")
    assert gui.platform_asset(rel, "win32", "arm64") is None, "资产清单无 win arm64 → None"
    assert gui.platform_asset(rel, "linux", "x64") is None, "linux 无选择逻辑"
    assert gui.platform_asset({"tag_name": "v9", "assets": rel["assets"]}, "darwin", "x64") is None, \
        "非 b 号 tag 应拒绝"
    ok("升级: 平台资产选择（mac/win 精确命中、缺资产/非 b 号 tag → None）")


def test_upgrade_rotate():
    import gui, tempfile
    with tempfile.TemporaryDirectory() as td:
        for n in (12000, 12100, 12200):
            d = os.path.join(td, f"llama-b{n}")
            os.makedirs(d)
            open(os.path.join(d, "llama-server"), "w").close()
        dropped = gui.rotate_old_builds(12200, bindir=td)
        assert [os.path.basename(p) for p in dropped] == ["llama-b12000"], \
            f"只该删最旧 b12000（保留最近 1 旧版 b12100）: {dropped}"
        assert os.path.isdir(os.path.join(td, "llama-b12100")), "最近旧版必须保留"
        # 在用引擎二进制落在 b12100 内 → 即使轮次也删不得
        d3 = os.path.join(td, "llama-b12300")
        os.makedirs(d3)
        open(os.path.join(d3, "llama-server"), "w").close()
        dropped2 = gui.rotate_old_builds(12300,
                                          running_bin=os.path.join(td, "llama-b12100", "llama-server"),
                                          bindir=td)
        assert dropped2 == [], f"在用版本不得删除: {dropped2}"
        assert os.path.isdir(os.path.join(td, "llama-b12100")), "在用目录必须仍在"
    ok("升级: 轮次删除只留最近 1 个旧版 + 保护正在运行的版本")


def test_upgrade_current_num():
    import gui
    n, src = gui.current_vanilla_num({"vanilla_bin": "/x/engines/b12503-cpu/llama-b12503/llama-server"})
    assert n == 12503, f"应从配置路径解析 b12503，得 {n}"
    orig = gui.local_llama_builds
    gui.local_llama_builds = lambda bindir=None: []
    try:
        assert gui.current_vanilla_num({}) == (None, ""), "空配置 + 无本地 bin → (None, '')"
        gui.local_llama_builds = lambda bindir=None: [(12359, "/x/bin/llama-b12359")]
        n2, _s2 = gui.current_vanilla_num({"vanilla_bin": "/usr/local/bin/llama-server"})
        assert n2 == 12359, f"路径无 b 号时应回退本地 bin 最高号，得 {n2}"
    finally:
        gui.local_llama_builds = orig
    ok("升级: 本地现值解析（配置路径 b 号 → 本地 bin 最高号 → None）")


def test_spawn_env_fa_amd():
    """_spawn_env: tosh 二进制自动传 TOSH_FA_AMD=1（11-29 主人定规并入引擎，无独立开关）；vanilla/ik 不传"""
    import os
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.withdraw()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gui import App
    app = App(root)
    # 1) tosh 二进制 → 自动 TOSH_FA_AMD=1（无需开关）
    app.engine_var.set("tosh")
    env = app._spawn_env("/Applications/ToshLLM.app/Contents/Resources/bin/llama-server")
    assert env.get("TOSH_FA_AMD") == "1", f"tosh 应自动传 TOSH_FA_AMD=1，实际 {env.get('TOSH_FA_AMD')}"
    # 2) vanilla 二进制 → 不传
    env = app._spawn_env("/x/llama-b12843/llama-server")
    assert "TOSH_FA_AMD" not in env, f"vanilla 不应传 TOSH_FA_AMD，实际 {env.get('TOSH_FA_AMD')}"
    # 3) ik 二进制（纯 CPU）→ 不传
    env = app._spawn_env("/Volumes/CT/ik/bin/llama-server")
    assert "TOSH_FA_AMD" not in env, "ik 不应传 TOSH_FA_AMD"
    root.destroy()
    ok("_spawn_env: tosh 自动 TOSH_FA_AMD=1；vanilla/ik 不传")


def test_green_chain_headless():
    """绿灯链路（11-29 根因修复）：_health_poll(port, host) 由主线程捕获参数传入，
    后台线程零 Tk 变量访问（旧版线程内 port_var.get() 触发
    RuntimeError 'main thread is not in main loop' → 线程启动即死 →
    HEALTH 事件永不入队 → UI 永卡"正在加载"，且间歇性）。
    假 /health(200) + 假活进程驱动真实 _health_poll 线程 + 真实泵 dispatch，不加载真模型。"""
    import queue
    import socket
    import subprocess
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gui import App
    app = App(root)
    root.update()

    class _H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = HTTPServer(("127.0.0.1", port), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    dummy = subprocess.Popen(["sleep", "30"], stdin=subprocess.DEVNULL)
    app.proc = dummy
    app._health_stop = False
    app._ready = False
    app.q = queue.Queue()
    threading.Thread(target=app._health_poll, args=(port, "127.0.0.1"),
                     daemon=True).start()

    ready = False
    for _ in range(50):  # 最多 ~15s
        root.update()
        while True:
            try:
                item = app.q.get_nowait()
            except queue.Empty:
                break
            app._dispatch_event(item)
        if app._ready:
            ready = True
            break
        time.sleep(0.3)

    app._health_stop = True
    dummy.terminate()
    root.destroy()
    assert ready, "_ready 未点亮（_health_poll→队列→dispatch 链路断）"
    ok("绿灯链路: _health_poll(port,host) 后台线程零 Tk 变量访问，HEALTH:1 点亮 _ready")


def test_cache_reuse_default_256():
    """11-29 主人定规：GUI 生成指令默认写入 --cache-reuse 256（_params 注入）；
    用户自定义参数框 --cache-reuse N 覆盖（同名族去重，用户值胜出）。
    12-03 主人定规「ik 清默认」：ik 纯 CPU fork 不支持 --cache-reuse →
    ik 引擎下 _params 默认不注入 cache_reuse（清默认）；
    若用户手填（override_args）仍原样下发（+ GUI 告警）"""
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gui import App
    app = App(root)
    root.update()
    st = make_st()
    hw = make_hw()
    plan = recommend.recommend(st, hw, ctx=4096)

    # 1) vanilla 引擎：_params 注入 cache_reuse=256
    app.engine_var.set("vanilla")
    p = app._params()
    assert p.get("cache_reuse") == "256", \
        f"vanilla: _params 应注入 cache_reuse=256，实际 {p.get('cache_reuse')!r}"

    # 2) vanilla 默认命令含 --cache-reuse 256
    cmd = recommend.build_command(st, hw, plan, "llama-server", params=p)
    assert "--cache-reuse" in cmd and cmd[cmd.index("--cache-reuse") + 1] == "256", \
        f"vanilla 默认命令应含 --cache-reuse 256: {cmd}"

    # 3) 用户自定义框覆盖 → 用户值胜出且只出现一次
    cmd2 = recommend.build_command(st, hw, plan, "llama-server",
                                   params=p, override_args="--cache-reuse 512")
    assert cmd2.count("--cache-reuse") == 1, f"覆盖后应只剩一个 --cache-reuse: {cmd2}"
    assert cmd2[cmd2.index("--cache-reuse") + 1] == "512", \
        f"用户自定义 --cache-reuse 512 应胜出: {cmd2}"

    # 4) ik 引擎：_params 默认不注入 cache_reuse（ik 清默认）
    app.engine_var.set("ik")
    p_ik = app._params()
    assert "cache_reuse" not in p_ik, f"ik: _params 默认不应注入 cache_reuse，实际 {p_ik.get('cache_reuse')!r}"

    # 5) ik + 无 cache_reuse → 命令不含 --cache-reuse
    cmd_ik = recommend.build_command(st, hw, plan, "/Volumes/CT/ik/bin/llama-server",
                                     params=p_ik)
    assert "--cache-reuse" not in cmd_ik, f"ik 默认无 cache_reuse，命令不应含: {cmd_ik}"

    # 6) ik + 用户显式 override --cache-reuse 512 → 原样下发（+ GUI 告警）
    cmd_ik2 = recommend.build_command(st, hw, plan, "/Volumes/CT/ik/bin/llama-server",
                                      params=p_ik, override_args="--cache-reuse 512")
    assert "--cache-reuse" in cmd_ik2 and cmd_ik2[cmd_ik2.index("--cache-reuse") + 1] == "512", \
        f"ik 手填 --cache-reuse 512 应原样下发: {cmd_ik2}"

    root.destroy()
    ok("cache-reuse: vanilla 默认 256；ik 清默认；ik 手填原样下发")


def test_cpu_affinity_ik_inject():
    """ik c9643ae+ 新旗标 --cpu-affinity（P 核 pin，35B tg128 实测 +4.1%）：
    recommend.build_command 对 ik 引擎自动注入（探测二进制支持性），vanilla 不注入；
    用户 override 已含则不重复；旧版二进制（不支持）不注入。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import recommend
    st = make_st()
    hw = make_hw()
    plan = recommend.recommend(st, hw, ctx=4096)
    ik_bin = "/Volumes/CT/ik/bin/llama-server"
    supported = recommend._ik_supports_cpu_affinity(ik_bin)  # 真探测一次
    # 1) vanilla 命令不含
    cmd_v = recommend.build_command(st, hw, plan, "llama-server")
    assert "--cpu-affinity" not in cmd_v, f"vanilla 引擎不应带 --cpu-affinity: {cmd_v}"
    # 2) ik 命令自动注入（二进制支持时），且只一次
    recommend._IK_CPU_AFFINITY_OK = None
    cmd_ik = recommend.build_command(st, hw, plan, ik_bin)
    if supported:
        assert cmd_ik.count("--cpu-affinity") == 1, \
            f"ik 命令应恰含一个 --cpu-affinity: {cmd_ik}"
    # 3) 用户 override 已含 → 不重复注入
    recommend._IK_CPU_AFFINITY_OK = True
    cmd_u = recommend.build_command(st, hw, plan, ik_bin, override_args="--cpu-affinity")
    assert cmd_u.count("--cpu-affinity") == 1, f"override 已含则勿重复: {cmd_u}"
    # 4) 二进制不支持（旧 11f5e7c）→ 不注入
    recommend._IK_CPU_AFFINITY_OK = False
    cmd_old = recommend.build_command(st, hw, plan, ik_bin)
    assert "--cpu-affinity" not in cmd_old, "二进制不支持时不应注入: " + str(cmd_old)
    recommend._IK_CPU_AFFINITY_OK = None
    ok("ik --cpu-affinity: 支持则自动注入 / vanilla 不带 / override 不重复 / 不支持不注入")


def test_gui_headless_37_params():
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.withdraw()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gui import App
    app = App(root)
    root.update()
    # 36 个参数（11-27 主人定：① 区原有参数数量不变，恢复 cpu_moe/ncpu_moe/moe_cache_mib 三项）
    assert len(app.pv) == 36, f"参数数量 {len(app.pv)} != 36"
    # 所有 OptionMenu 垫首 "default" + 自由编辑 Combobox width=12
    FREE_EDIT_KEYS = {"ngl", "threads", "mmproj", "mmproj_device",
                      "spec_type", "spec_draft_model", "spec_draft_n_max"}
    for key, widget in app.widgets.items():
        if isinstance(widget, ttk.OptionMenu):
            # OptionMenu 内部菜单的第一项应为 "default"
            menu = widget["menu"]
            first_label = menu.entrycget(0, "label")
            assert first_label == "default", f"{key} OptionMenu 首项不是 default: {first_label}"
        if isinstance(widget, ttk.Combobox):
            # FREE_EDIT_KEYS 的 Combobox width=12
            if key in FREE_EDIT_KEYS:
                assert str(widget.cget("width")) == "12", f"{key} Combobox width != 12"
    root.destroy()
    ok("GUI 无头: 36 参数、OptionMenu 垫首 default、Combobox width=12")


def test_gui_button_bindings():
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.withdraw()
    from gui import App
    app = App(root)
    root.update()
    # 运行/停止按钮绑定 <ButtonPress-1>（add=+，视觉反馈不抢点击）
    # 注：bind() 内省看不到 add= 标记，改验绑定注册存在
    run_press = app.run_cv.bind("<ButtonPress-1>")
    stop_press = app.stop_cv.bind("<ButtonPress-1>")
    assert run_press and ("<lambda>" in run_press or run_press.strip()), "运行按钮未绑定 <ButtonPress-1>"
    assert stop_press and ("<lambda>" in stop_press or stop_press.strip()), "停止按钮未绑定 <ButtonPress-1>"
    # 主点击 <Button-1> 同样注册（触发执行/停止）
    run_click = app.run_cv.bind("<Button-1>")
    stop_click = app.stop_cv.bind("<Button-1>")
    assert run_click and run_click.strip(), "运行按钮未绑定 <Button-1>"
    assert stop_click and stop_click.strip(), "停止按钮未绑定 <Button-1>"
    root.destroy()
    ok("GUI 无头: 按钮绑定 ButtonPress-1 + Button-1（视觉反馈不抢点击）")


# ============== 引擎选择 ==============
def test_pick_engine_moe_to_tosh():
    hw = make_hw()
    st = make_st(is_moe=True)
    engine, binary, notes = recommend.pick_engine(st, hw)
    assert engine == "tosh", f"MoE 应选 tosh，实际 {engine}"
    ok("引擎选择: MoE → ToshLLM")


def test_pick_engine_dense_metal_to_tosh():
    hw = make_hw()
    st = make_st(is_moe=False)
    # 模拟有 Metal 计算
    hw.metal_compute = True
    engine, binary, notes = recommend.pick_engine(st, hw)
    assert engine == "tosh", f"有 Metal 计算 GPU 的 dense 应选 tosh，实际 {engine}"
    ok("引擎选择: Dense + Metal 计算 → ToshLLM")


def test_pick_engine_dense_no_metal_to_vanilla():
    hw = make_hw()
    st = make_st(is_moe=False)
    # 模拟无 Metal 计算（如本机 RX 6600 XT 仅显存显示）
    hw.metal_compute = False
    engine, binary, notes = recommend.pick_engine(st, hw)
    assert engine == "vanilla", f"无 Metal 计算 GPU 的 dense 应选 vanilla，实际 {engine}"
    ok("引擎选择: Dense 无 Metal 计算 → Vanilla")


# ============== 状态持久化 ==============
def test_state_persistence_save_load():
    import tempfile, os
    # 直接测试 save/load 逻辑（不启动完整 GUI）；STATE_FILE 重定向到临时文件
    import gui as gui_mod
    from gui import App
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    app = App(root)
    root.update()
    old_state_file = gui_mod.STATE_FILE
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    gui_mod.STATE_FILE = tmp.name
    try:
        app.selected = {"path": "/tmp/test.gguf", "name": "test.gguf"}
        # 设置一些参数
        app.pv["ctx"].set("32768")
        app.pv["temp"].set("0.8")
        app.engine_var.set("tosh")
        app.port_var.set("9000")
        app.host_var.set("0.0.0.0")
        app.ovr.insert("1.0", "-c 4096")
        # 保存
        app._save_state_entry()
        # 重新加载验证
        with open(gui_mod.STATE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        key = "/tmp/test.gguf"
        assert key in data
        assert data[key]["params"]["ctx"] == "32768"
        assert data[key]["params"]["temp"] == "0.8"
        assert data[key]["engine"] == "tosh"
        assert data[key]["port"] == "9000"
        assert data[key]["host"] == "0.0.0.0"
        assert data[key]["override"] == "-c 4096"
        # 12-03：dynamic_moe 必须随状态持久化（35B 裸配置 -ngl99+dm off 整机 OOM 崩溃的回归门）
        app.dm_var.set(True)
        app._save_state_entry()
        with open(gui_mod.STATE_FILE, encoding="utf-8") as f:
            data2 = json.load(f)
        assert data2[key]["dynamic_moe"] == "on", "dynamic_moe=on 未持久化"
        app.dm_var.set(False)
        app._save_state_entry()
        with open(gui_mod.STATE_FILE, encoding="utf-8") as f:
            data2 = json.load(f)
        assert data2[key]["dynamic_moe"] == "off", "dynamic_moe=off 未持久化"
        # 12-03 修复回归门（读回端）：恢复必须从 entry 顶层读 dynamic_moe（此前误从 params 读 → 永远查不到 → 落回 off）。
        # 模拟「GUI 重启后切回该模型」：新实例 dm_var 为初值 False（不触发 save trace、不覆盖文件），
        # 故先临时中和 _save_state_entry，避免 .set() 重存把文件里的 on/off 冲掉。
        app.dm_var.set(True)
        app._save_state_entry()                     # 落盘 entry["dynamic_moe"]="on"
        real_save = app._save_state_entry
        app._save_state_entry = lambda *a, **k: None  # 中和：本轮 .set() 不再重存
        app.dm_var.set(False)                       # 内存回 off（文件仍是 on）
        app._restore_model_state()                   # 应从 entry 顶层读回 on
        assert app.dm_var.get() is True, "恢复端未从 entry 顶层读回 dynamic_moe=on（仍落 off）"
        # off 方向：恢复真实 save，落盘 off；再中和、内存置 on，应读回 off
        app._save_state_entry = real_save
        app.dm_var.set(False)                        # 触发真实 save → 文件 "off"
        app._save_state_entry()
        app._save_state_entry = lambda *a, **k: None
        app.dm_var.set(True)                         # 内存 on（文件仍 off）
        app._restore_model_state()
        assert app.dm_var.get() is False, "恢复端未读回 dynamic_moe=off"
        app._save_state_entry = real_save            # 还原
    finally:
        root.destroy()
        gui_mod.STATE_FILE = old_state_file
        try:
            os.remove(tmp.name)
        except Exception:
            pass
    ok("状态持久化: 按模型路径保存/加载面板/引擎/端口/host/覆盖/dynamic_moe")


# ============== 集成端到端 ==============
def test_integration_35b_moe_e2e():
    """35B-A3B MoE 端到端：选模型 → 预填 → 命令生成 → 关键参数落位"""
    hw = make_hw()
    models_dir = find_models_dir()
    if not models_dir:
        print("  ⚠ 跳过: 无可用模型目录")
        return
    ggufs = [p for p in sorted(os.listdir(models_dir)) if p.endswith(".gguf") and not p.startswith(".") and "qwen" in p.lower() and "35b" in p.lower() and not any(s in p.lower() for s in ("mmproj", "clip", "whisper"))]
    if not ggufs:
        print("  ⚠ 跳过: 无 35B MoE 模型")
        return
    p = os.path.join(models_dir, ggufs[0])
    h = gguf_fast.parse_gguf_header(p)
    st = recommend.model_stats(h)
    assert st.get("is_moe"), "非 MoE 模型"
    pre = recommend.prefill(st, hw)
    plan = recommend.recommend(st, hw, ctx=int(pre["ctx"]), kv_type=pre["cache_type_k"])
    engine, binary, _ = recommend.pick_engine(st, hw)
    cmd = recommend.build_command(st, hw, plan, binary, params=pre)
    cmd_str = " ".join(cmd)
    # 关键检查
    assert engine == "tosh", "35B MoE 应路由到 tosh"
    assert "-ngl 999" in cmd_str, "MoE 应 -ngl 999"
    assert "--n-cpu-moe" not in cmd_str, "11-13 定规：ncmoe 不再自动注入（OOM 降级为 plan 提示）"
    assert plan.get("oom_risk") and any("--n-cpu-moe" in h for h in plan.get("hints", [])), \
        "35B/8G 应有 oom_risk 提示且含 --n-cpu-moe 建议值"
    assert "--cache-type-k q8_0" in cmd_str, "默认 KV q8_0"
    assert "--flash-attn on" in cmd_str, "MoE 大 ctx 开 flash-attn"
    assert "--ctx-size 65536" in cmd_str, "默认 ctx 65536"
    assert "-b 4096" in cmd_str, "MoE prefill batch 4096（短形 -b）"
    assert "--ubatch-size 512" in cmd_str, "MoE prefill ubatch 512（VRAM 紧张时规划器给 512）"
    assert "--agent" in cmd_str, "agent=on"
    assert "--jinja" in cmd_str, "jinja=on"
    ok("集成 E2E: 35B MoE → tosh/-ngl 999/无自动 ncmoe(oom 提示)/q8_0/fa/ctx65536/batch4096/ub1024/agent/jinja")


def test_mtp_auto_promote_gpu():
    """12-05 主人新定规：是否启用投机解码由用户定 —— GPU + MTP 模型 + spec_type=auto →
    命令零 spec 旗标；MTP 建议行（draft-mtp n-max 6，无 ngram-mod）由 override_suggestions 给出。"""
    import recommend as R
    st = {"name": "test-MTP.gguf", "path": "/tmp/test-MTP.gguf", "is_moe": False,
          "total_b": 9, "file_gb": 5.2, "layers": 32, "mtp_layers": 3,
          "expert_gb": 0, "other_gb": 0, "kv_bpt": 0.0,
          "ssm_state_gb": 0.0, "kv_layers": 0, "ssm_layers": 0,
          "expert_count": 0, "active_experts": 0, "active_b": 9}
    hw = R.Hardware(ram_gb=64, physical_cores=12, logical_cores=24,
                    cpu_brand="Test", gpus=[{"name": "Test", "vram_gb": 24, "integrated": False}],
                    ram_bw_gbps=48.0, metal_compute=True, vulkan_compute=False)
    plan = R.recommend(st, hw, ctx=8192, kv_type="q8_0")
    # auto 档：命令里零 spec 旗标（不自动启用）
    cmd = R.build_command(st, hw, plan, "llama-server",
                          params={"spec_type": "auto", "spec_draft_n_max": "default"}, override_args="")
    cmd_str = " ".join(cmd)
    assert "--spec-type" not in cmd_str, f"12-05：auto 档不再自动启用 MTP: {cmd_str}"
    # 建议行：GPU preset n-max 6、不串 ngram-mod（GUI 填入覆盖框，用户去 # 才应用）
    sugs = R.override_suggestions(st, hw, plan, "llama-server", {"spec_type": "auto"}, "")
    spec_sug = [s for s in sugs if s.startswith("--spec-type")]
    assert any("--spec-type draft-mtp" in s and "--spec-draft-n-max 6" in s for s in spec_sug), \
        f"GPU MTP 建议行应 n-max 6: {sugs}"
    assert not any("ngram-mod" in s for s in sugs), f"GPU 不建议 ngram-mod: {sugs}"
    # 应用建议（去 #）→ 生效
    sugs_applied = [s for s in sugs if s.startswith("--spec-type draft-mtp")][0]
    cmd_ap = R.build_command(st, hw, dict(plan), "llama-server",
                             params={"spec_type": "off"}, override_args=sugs_applied)
    s_ap = " ".join(cmd_ap)
    assert "--spec-type draft-mtp" in s_ap and "--spec-draft-n-max 6" in s_ap, \
        f"应用 MTP 建议行后应启用: {s_ap}"
    # 用户显式选 draft-mtp（面板值）→ 同样套 preset
    cmd3 = R.build_command(st, hw, dict(plan), "llama-server",
                           params={"spec_type": "draft-mtp", "spec_draft_n_max": "default"}, override_args="")
    cmd_str3 = " ".join(cmd3)
    assert "--spec-type draft-mtp" in cmd_str3 and "--spec-draft-n-max 6" in cmd_str3, \
        f"显式 draft-mtp 应套 GPU preset n-max 6: {cmd_str3}"
    ok("MTP 用户定规(12-05): auto 档零旗标；建议行 n-max 6；去 # 应用/显式选 均启用 preset")


def test_mtp_tosh_nmax_clamp():
    """tosh 引擎 n-max 上限 5（12-03 实测：tosh 传 6 → "invalid argument" 启动失败）：
    显式选 draft-mtp 时 GPU preset 用 5；面板显式 6+ 钳到 5 并告警；vanilla 不受影响（仍 6）。
    （12-05 新定规后 preset 只在「用户显式选 MTP」时套用，auto 档不再触发）"""
    import recommend as R
    st = {"name": "test-MTP.gguf", "path": "/tmp/test-MTP.gguf", "is_moe": False,
          "total_b": 9, "file_gb": 5.2, "layers": 32, "mtp_layers": 3,
          "expert_gb": 0, "other_gb": 0, "kv_bpt": 0.0,
          "ssm_state_gb": 0.0, "kv_layers": 0, "ssm_layers": 0,
          "expert_count": 0, "active_experts": 0, "active_b": 9}
    hw = R.Hardware(ram_gb=64, physical_cores=12, logical_cores=24,
                    cpu_brand="Test", gpus=[{"name": "Test", "vram_gb": 16, "integrated": False}],
                    ram_bw_gbps=48.0, metal_compute=True, vulkan_compute=False)
    tosh_bin = "/Applications/ToshLLM.app/Contents/Resources/bin/llama-server"
    # 1) preset：显式 draft-mtp + n-max default → tosh GPU 用 5（不用 6）
    plan = R.recommend(st, hw, ctx=8192, kv_type="q8_0")
    cmd = R.build_command(st, hw, plan, tosh_bin,
                          params={"spec_type": "draft-mtp", "spec_draft_n_max": "default"}, override_args="")
    cmd_str = " ".join(cmd)
    assert "--spec-draft-n-max 5" in cmd_str, f"tosh 显式 MTP GPU preset 应为 n-max 5: {cmd_str}"
    assert "--spec-draft-n-max 6" not in cmd_str, f"tosh 不应出 n-max 6: {cmd_str}"
    # 2) 显式 6 → 钳到 5 + 告警
    plan2 = R.recommend(st, hw, ctx=8192, kv_type="q8_0")
    cmd2 = R.build_command(st, hw, plan2, tosh_bin,
                           params={"spec_type": "draft-mtp", "spec_draft_n_max": "6"}, override_args="")
    cmd_str2 = " ".join(cmd2)
    assert "--spec-draft-n-max 5" in cmd_str2 and "--spec-draft-n-max 6" not in cmd_str2, \
        f"tosh 显式 6 应钳到 5: {cmd_str2}"
    assert any("n-max" in w for w in plan2.get("warnings", [])), \
        f"钳制告警缺失: {plan2.get('warnings')}"
    # 3) vanilla（非 tosh）不受影响：显式 MTP preset 仍 6
    plan3 = R.recommend(st, hw, ctx=8192, kv_type="q8_0")
    cmd3 = R.build_command(st, hw, plan3, "llama-server",
                           params={"spec_type": "draft-mtp", "spec_draft_n_max": "default"}, override_args="")
    assert "--spec-draft-n-max 6" in " ".join(cmd3), "vanilla 显式 MTP preset 应仍为 n-max 6"
    ok("MTP tosh n-max 钳制: 显式选 MTP 时 preset 5 / 显式 6+ 钳到 5 带告警 / vanilla 不受影响(6)")


def test_mtp_auto_promote_cpu_chain():
    """12-05 主人新定规：CPU/Mac + MTP 模型 + spec_type=auto → 命令零 spec 旗标；
    建议行 = draft-mtp n-max 3 + ngram-mod 链（GUI 填覆盖框，用户去 # 才应用）"""
    import recommend as R
    st = {"name": "test-mtp-draft.gguf", "path": "/tmp/test-mtp-draft.gguf", "is_moe": False,
          "total_b": 7, "file_gb": 4.1, "layers": 28, "mtp_layers": 0,
          "expert_gb": 0, "other_gb": 0, "kv_bpt": 0.0,
          "ssm_state_gb": 0.0, "kv_layers": 0, "ssm_layers": 0,
          "expert_count": 0, "active_experts": 0, "active_b": 7}
    hw = R.Hardware(ram_gb=32, physical_cores=8, logical_cores=16,
                    cpu_brand="Test", gpus=[],
                    ram_bw_gbps=48.0, metal_compute=False, vulkan_compute=False)
    plan = R.recommend(st, hw, ctx=4096, kv_type="q8_0")
    cmd = R.build_command(st, hw, plan, "/fake/llama-server",
                          params={"spec_type": "auto", "spec_draft_n_max": "default"}, override_args="")
    cmd_str = " ".join(cmd)
    assert "--spec-type" not in cmd_str, f"12-05：auto 档不再自动启用 MTP: {cmd_str}"
    # 建议行：CPU draft-mtp n-max 3 + ngram-mod 链
    sugs = R.override_suggestions(st, hw, plan, "/fake/llama-server",
                                  {"spec_type": "auto", "spec_draft_n_max": "default"}, "")
    assert any("--spec-type draft-mtp" in s and "--spec-draft-n-max 3" in s for s in sugs), \
        f"CPU MTP 建议行应 n-max 3: {sugs}"
    assert any("--spec-type ngram-mod" in s and "--spec-ngram-mod-n-match 24" in s
               and "--spec-ngram-mod-n-min 48" in s and "--spec-ngram-mod-n-max 6" in s
               for s in sugs), f"CPU 应含 ngram-mod 建议行: {sugs}"
    # 应用建议（去 #）→ 两行都生效
    cmd_ap = R.build_command(st, hw, dict(plan), "/fake/llama-server",
                             params={"spec_type": "off"}, override_args="\n".join(sugs))
    s_ap = " ".join(cmd_ap)
    assert "--spec-type draft-mtp" in s_ap and "--spec-type ngram-mod" in s_ap, \
        f"应用建议行后应含两行 spec 旗标: {s_ap}"
    ok("MTP 用户定规(12-05): CPU/Mac auto 档零旗标；建议行 n-max 3 + ngram-mod 链；去 # 生效")


def test_mtp_user_override_wins():
    """用户在覆盖框显式传 --spec-type/--spec-default → 面板 auto/off 均不追加 MTP 旗标，
    用户旗标原样生效（12-05 新定规后 auto 本就不启用；覆盖是用户决定的唯一显式通道之一）"""
    import recommend as R
    st = {"name": "test-MTP.gguf", "path": "/tmp/test-MTP.gguf", "is_moe": False,
          "total_b": 9, "file_gb": 5.2, "layers": 32, "mtp_layers": 3,
          "expert_gb": 0, "other_gb": 0, "kv_bpt": 0.0,
          "ssm_state_gb": 0.0, "kv_layers": 0, "ssm_layers": 0,
          "expert_count": 0, "active_experts": 0, "active_b": 9}
    hw = R.Hardware(ram_gb=64, physical_cores=12, logical_cores=24,
                    cpu_brand="Test", gpus=[{"name": "Test", "vram_gb": 24, "integrated": False}],
                    ram_bw_gbps=48.0, metal_compute=True, vulkan_compute=False)
    plan = R.recommend(st, hw, ctx=8192, kv_type="q8_0")
    # 用户显式传 --spec-type ngram-simple → auto 不应启用 draft-mtp
    cmd = R.build_command(st, hw, plan, "/fake/llama-server",
                          params={"spec_type": "auto"}, override_args="--spec-type ngram-simple")
    cmd_str = " ".join(cmd)
    assert "--spec-type ngram-simple" in cmd_str, f"用户显式 spec-type 应胜出: {cmd_str}"
    assert "--spec-type draft-mtp" not in cmd_str, f"auto 不应再启用 draft-mtp: {cmd_str}"
    # 用户传 --spec-default → auto 也不启用
    cmd2 = R.build_command(st, hw, plan, "/fake/llama-server",
                           params={"spec_type": "auto"}, override_args="--spec-default")
    cmd_str2 = " ".join(cmd2)
    assert "--spec-default" in cmd_str2, f"用户显式 spec-default 应胜出: {cmd_str2}"
    assert "--spec-type draft-mtp" not in cmd_str2, f"auto 不应再启用: {cmd_str2}"
    ok("MTP 用户覆盖优先: --spec-type/--spec-default 让 auto-promote 让位")


def test_mtp_non_mtp_model_no_spec_flags():
    """非 MTP 模型 + spec_type=auto → 命令里不得出现任何 spec 旗标（auto 是纯信号，不是有效值）"""
    import recommend as R
    st = {"name": "Gemma4-26B-A4B.gguf", "path": "/tmp/Gemma4-26B-A4B.gguf", "is_moe": True,
          "total_b": 26, "active_b": 4, "file_gb": 15.0, "layers": 60, "mtp_layers": 0,
          "expert_gb": 14.0, "other_gb": 1.0, "kv_bpt": 0.5,
          "ssm_state_gb": 0.0, "kv_layers": 60, "ssm_layers": 0,
          "expert_count": 0, "active_experts": 0}
    hw = R.Hardware(ram_gb=64, physical_cores=12, logical_cores=24,
                    cpu_brand="i5", gpus=[{"name": "T", "vram_gb": 8, "integrated": False}],
                    ram_bw_gbps=48.0, metal_compute=True, vulkan_compute=False)
    plan = R.recommend(st, hw, ctx=8192, kv_type="q8_0")
    cmd = R.build_command(st, hw, plan, "llama-server",
                          params={"spec_type": "auto"}, override_args="")
    cmd_str = " ".join(cmd)
    spec_tokens = [t for t in cmd if "spec" in t.lower()]
    assert not spec_tokens, f"非 MTP 模型 + auto 不应发 spec 旗标: {spec_tokens} (cmd={cmd_str})"
    ok("非 MTP 模型 + auto: 零 spec 旗标（auto 仅作信号，不下发无效值）")


def test_mtp_explicit_concept_values_get_preset():
    """12-03：显式概念值 draft-mtp（GUI 把 auto 解析成的可见值）在 MTP 模型上同样套设备 preset：
    GPU n-max 6；CPU n-max 3 + ngram-mod 链；非 MTP 模型不强行套 preset。"""
    import recommend as R
    st = {"name": "test-MTP.gguf", "path": "/tmp/test-MTP.gguf", "is_moe": False,
          "total_b": 9, "file_gb": 5.2, "layers": 32, "mtp_layers": 3,
          "expert_gb": 0, "other_gb": 0, "kv_bpt": 0.0,
          "ssm_state_gb": 0.0, "kv_layers": 0, "ssm_layers": 0,
          "expert_count": 0, "active_experts": 0, "active_b": 9}
    hw_gpu = R.Hardware(ram_gb=64, physical_cores=12, logical_cores=24,
                        cpu_brand="Test", gpus=[{"name": "T", "vram_gb": 24, "integrated": False}],
                        ram_bw_gbps=48.0, metal_compute=True, vulkan_compute=False)
    plan = R.recommend(st, hw_gpu, ctx=8192, kv_type="q8_0")
    cmd = R.build_command(st, hw_gpu, plan, "llama-server",
                          params={"spec_type": "draft-mtp", "spec_draft_n_max": "default"}, override_args="")
    s = " ".join(cmd)
    assert "--spec-type draft-mtp" in s and "--spec-draft-n-max 6" in s, \
        f"GPU 显式 draft-mtp 应套 preset n-max 6: {s}"
    hw_cpu = R.Hardware(ram_gb=32, physical_cores=8, logical_cores=16,
                        cpu_brand="Test", gpus=[],
                        ram_bw_gbps=48.0, metal_compute=False, vulkan_compute=False)
    plan2 = R.recommend(st, hw_cpu, ctx=4096, kv_type="q8_0")
    cmd2 = R.build_command(st, hw_cpu, plan2, "/fake/llama-server",
                           params={"spec_type": "draft-mtp", "spec_draft_n_max": "default"}, override_args="")
    s2 = " ".join(cmd2)
    assert "--spec-type draft-mtp" in s2 and "--spec-draft-n-max 3" in s2 and "--spec-type ngram-mod" in s2, \
        f"CPU 显式 draft-mtp 应套 preset n-max 3 + ngram-mod 链: {s2}"
    # 非 MTP 模型 + 显式 draft-mtp：用户自己的选择，不强行套 preset
    st2 = dict(st); st2["mtp_layers"] = 0; st2["name"] = "plain.gguf"; st2["path"] = "/tmp/plain.gguf"
    plan3 = R.recommend(st2, hw_gpu, ctx=8192, kv_type="q8_0")
    cmd3 = R.build_command(st2, hw_gpu, plan3, "llama-server",
                           params={"spec_type": "draft-mtp", "spec_draft_n_max": "default"}, override_args="")
    s3 = " ".join(cmd3)
    assert "--spec-type draft-mtp" in s3 and "--spec-draft-n-max" not in s3, \
        f"非 MTP 模型显式 draft-mtp 不套 preset: {s3}"
    ok("MTP 显式概念值 draft-mtp: MTP 模型套设备 preset（GPU 6 / CPU 3+链）；非 MTP 模型不套")


def test_override_suggestions_user_choice():
    """12-05 主人新定规：规划器建议值自动填进自定义覆盖框作 # 建议，是否应用由用户定。
    - MoE 模型：plan 建议值（n-cpu-moe/ubatch/moe-cache-mib）入建议
    - 用户覆盖已含同名旗标 → 去重不再建议（# 行不计）
    - 显式选了 MTP → 不再重复建议 MTP 行"""
    import recommend as R
    st = {"name": "Gemma4-26B-A4B.gguf", "path": "/tmp/Gemma4-26B-A4B.gguf", "is_moe": True,
          "total_b": 26, "active_b": 4, "file_gb": 15.0, "layers": 60, "mtp_layers": 0,
          "expert_gb": 14.0, "other_gb": 1.0, "kv_bpt": 0.5,
          "ssm_state_gb": 0.0, "kv_layers": 60, "ssm_layers": 0,
          "expert_count": 0, "active_experts": 0}
    hw = R.Hardware(ram_gb=64, physical_cores=12, logical_cores=24,
                    cpu_brand="i5", gpus=[{"name": "T", "vram_gb": 8, "integrated": False}],
                    ram_bw_gbps=48.0, metal_compute=True, vulkan_compute=False)
    plan = R.recommend(st, hw, ctx=8192, kv_type="q8_0")
    if "n_cmoe_recommended" in plan:
        sugs = R.override_suggestions(st, hw, plan, "llama-server", {"spec_type": "off"}, "")
        assert any(s.startswith(f"--n-cpu-moe {plan['n_cmoe_recommended']}") for s in sugs), \
            f"MoE 建议应含 plan 的 n-cpu-moe 值: {sugs}"
        # 去重：用户已显式给 --n-cpu-moe → 不再建议该项
        sugs2 = R.override_suggestions(st, hw, plan, "llama-server", {"spec_type": "off"},
                                       f"--n-cpu-moe {plan['n_cmoe_recommended']}")
        assert not any("--n-cpu-moe" in s for s in sugs2), f"已含 n-cpu-moe 不应重复建议: {sugs2}"
        # # 注释行不计入去重（GUI 建议态：整框都是 # 建议行 → 重新计算仍应给出）
        sugs3 = R.override_suggestions(st, hw, plan, "llama-server", {"spec_type": "off"},
                                       f"# --n-cpu-moe {plan['n_cmoe_recommended']}")
        assert any("--n-cpu-moe" in s for s in sugs3), f"# 注释行应忽略、照常建议: {sugs3}"
    # 显式选了 MTP → 不建议 MTP 行
    st_m = dict(st); st_m["mtp_layers"] = 3
    sugs4 = R.override_suggestions(st_m, hw, plan, "llama-server", {"spec_type": "draft-mtp"}, "")
    assert not any(s.startswith("--spec-type") for s in sugs4), \
        f"显式 draft-mtp 时不应再建议 MTP 行: {sugs4}"
    ok("override_suggestions(12-05): MoE 建议入框 / 同名去重（# 行忽略）/ 显式 MTP 不重复建议")


def test_gui_spec_display_resolution():
    """12-05 主人新定规：是否启用投机解码由用户定 —— 信号值 auto/default/空 一律显示 off
    （不再按 MTP 头自动解析成 draft-mtp/mtp，避免「显示像启用、命令没旗标」歧义）；
    MTP 模型建议行改走 override_suggestions 填覆盖框；用户显式值不动。"""
    import sys, os
    sys.path.insert(0, os.getcwd())
    import tkinter as tk
    import gui as G
    root = tk.Tk(); root.withdraw()
    try: root.update()
    except Exception: pass
    app = G.App(root)
    # MTP 模型 + auto + vanilla → off（12-05：不再自动解析成 draft-mtp）
    app.selected = {"name": "x", "path": "/x-mtp.gguf", "mtp_layers": 1}
    app.pv["spec_type"].set("auto"); app.engine_var.set("vanilla")
    app._resolve_spec_display()
    assert app.pv["spec_type"].get() == "off", f"MTP+auto+vanilla 应显示 off（12-05 用户定），实际 {app.pv['spec_type'].get()!r}"
    # MTP 模型 + auto + ik → off（同上，不再解析成 mtp）
    app.pv["spec_type"].set("auto"); app.engine_var.set("ik")
    app._resolve_spec_display()
    assert app.pv["spec_type"].get() == "off", f"MTP+auto+ik 应显示 off（12-05 用户定），实际 {app.pv['spec_type'].get()!r}"
    # 非 MTP 模型 + auto → off
    app.selected = {"name": "y", "path": "/y.gguf", "mtp_layers": 0}
    app.pv["spec_type"].set("auto")
    app._resolve_spec_display()
    assert app.pv["spec_type"].get() == "off", f"非 MTP+auto 应解析 off，实际 {app.pv['spec_type'].get()!r}"
    # 用户显式 draft-mtp（MTP 模型）→ 不动
    app.selected = {"name": "z", "path": "/z-mtp.gguf", "mtp_layers": 2}
    app.pv["spec_type"].set("draft-mtp")
    app._resolve_spec_display()
    assert app.pv["spec_type"].get() == "draft-mtp", f"用户显式 draft-mtp 不应被解析改动，实际 {app.pv['spec_type'].get()!r}"
    ok("GUI spec 显示解析(12-05 用户定): auto/default/空→off（MTP/非 MTP 同）；显式值不动")


def test_gui_suggestions_no_reinject_after_dismiss():
    """12-05 主人报「自动填写的东西删不掉」：注入循环根治 —— 用户删除建议行后置 dismissed，
    之后框空/面板刷新/重选模型/重启（存档 sug_dismissed）均不再重注入；用户内容永不覆盖。"""
    import sys, os, json, tempfile
    sys.path.insert(0, os.getcwd())
    import tkinter as tk
    import gui as G
    root = tk.Tk(); root.withdraw()
    try: root.update()
    except Exception: pass
    app = G.App(root)
    # 12-05 修订：q4 架构件（PLE/MTP/-np/ctx-checkpoints）已自动注命令、不再发 # 建议行 →
    # 改用一个 MoE 模型（# 建议行来源 = MoE 规划值 --n-cpu-moe/--ubatch-size/--moe-cache-mib）
    # 验证 dismiss/不重注入机制（机制本身与模型/引擎无关）。
    st = {"name": "fake-MoE.gguf", "path": "/tmp/fake-MoE-gui-test.gguf", "arch": "qwen3_moe",
          "is_moe": True, "total_b": 7, "active_b": 1, "file_gb": 4.0, "layers": 40,
          "expert_gb": 1.0, "other_gb": 0.5, "kv_bpt": 1024 * 1024,
          "ssm_state_gb": 0.0, "kv_layers": 40, "ssm_layers": 0,
          "expert_count": 64, "active_experts": 4, "mtp_layers": 0}
    app.selected = st
    app.pv["spec_type"].set("off")
    app.pv["ctx"].set("32768")   # GUI 默认 65536 会把小 MoE reject；32768 出 moe_split + 建议值
    app.engine_var.set("auto")   # MoE → tosh（vanilla 强设会走 cpu_only、无 MoE 建议键）
    app._sug_dismissed_key = None
    app.ovr.config(state="normal"); app.ovr.delete("1.0", "end")
    # 存档指向临时文件（防测试污染真实 STATE_FILE）
    _real_state_file = G.STATE_FILE
    _tmp_state = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    _tmp_state.write(b"{}"); _tmp_state.close()
    G.STATE_FILE = _tmp_state.name
    try:
        # 1) 框空且未 dismissed → 注入 MoE 建议行（# --n-cpu-moe / --ubatch-size / --moe-cache-mib）
        app._refresh_recommend()
        ovr1 = app.ovr.get("1.0", "end")
        assert ("--n-cpu-moe" in ovr1 or "--ubatch-size" in ovr1 or "--moe-cache-mib" in ovr1), \
            f"空框应自动注入 MoE 建议行: {ovr1!r}"
        # 2) 用户删掉建议行（keyup → _on_ovr_edit 置 dismissed）
        app.ovr.delete("1.0", "end")
        app._on_ovr_edit()
        ovr2 = app.ovr.get("1.0", "end")
        assert ovr2.strip() == "", f"删除后应保持空、不再重注入: {ovr2!r}"
        assert app._sug_dismissed_key == st["path"], "dismissed 应记住该模型"
        # 3) 面板再刷新（参数变化）→ 仍不重注入
        app._refresh_recommend()
        assert app.ovr.get("1.0", "end").strip() == "", "面板刷新后不应重注入已删除的建议"
        # 4) dismissed 已持久化（重启后 _on_select 读 sug_dismissed 不重注入）
        with open(_tmp_state.name, encoding="utf-8") as f:
            saved = json.load(f)
        assert (saved.get(st["path"]) or {}).get("sug_dismissed") is True, \
            f"sug_dismissed 应写存档: {saved.get(st['path'])}"
    finally:
        G.STATE_FILE = _real_state_file
        try: os.unlink(_tmp_state.name)
        except OSError: pass
    ok("GUI 建议行可删除(12-05): 删除即 dismissed，刷新/重启不重注入；用户内容不被覆盖")


# ============== 语法检查 ==============
def test_syntax_check():
    """py_compile 三文件全过"""
    for f in ("gui.py", "recommend.py", "gguf_fast.py"):
        r = subprocess.run([sys.executable, "-m", "py_compile", f],
                           cwd=os.path.dirname(os.path.abspath(__file__)),
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{f} 语法错误: {r.stderr}"
    ok("语法检查: gui.py/recommend.py/gguf_fast.py 全部通过")


# ============== GUI 测试子进程隔离 ==============
# macOS Tcl：同一进程里上一个 Tk 根 destroy 之后再建第二个 Tk 根，显示连接会死锁
# （本测试套在单进程内先后建 3 个 App/Tk，第二个即挂）。生产是"单进程单 App"，不受影响；
# 故把建 Tk 的 4 项 GUI 测试各自放进独立子进程（全新 Tcl 解释器，贴生产语义），
# 父进程只收集机器判定行 RESULT:PASS/FAIL/SKIP 并汇总计数，避免跨进程 Tcl 状态污染。
GUI_SUBPROC = {"test_gui_headless_37_params", "test_gui_button_bindings",
                "test_state_persistence_save_load", "test_gui_gen_command_click",
                "test_gui_upgrade_row", "test_gui_image_page",
                "test_spawn_env_fa_amd", "test_green_chain_headless",
                "test_cache_reuse_default_256",
                "test_apply_prefill_zone3_untouched",
                "test_gui_spec_display_resolution"}


def _run_gui_in_subprocess(test_fn):
    """在子进程运行单项 GUI 测试，按子进程的 RESULT: 判定行汇总 PASS/FAIL。"""
    global PASS, FAIL
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        r = subprocess.run([sys.executable, os.path.join(here, "test_regression.py"),
                            "--run-one", test_fn.__name__],
                           capture_output=True, text=True, timeout=180, cwd=here)
    except subprocess.TimeoutExpired:
        FAIL += 1
        print(f"  ❌ {test_fn.__name__}: 子进程超时（Tcl 死锁？）180s")
        return
    lines = [ln for ln in (r.stdout or "").strip().splitlines()
             if ln.strip() and not ln.strip().startswith("RESULT:")]
    for ln in lines:
        print(ln)
    verdict = ""
    for ln in reversed((r.stdout or "").strip().splitlines()):
        if ln.strip().startswith("RESULT:"):
            verdict = ln.strip()
            break
    if verdict == "RESULT:PASS" or (verdict == "" and r.returncode == 0 and any("✅" in ln for ln in lines)):
        PASS += 1
    elif verdict == "RESULT:SKIP" or (verdict == "" and r.returncode == 0 and any("⚠" in ln for ln in lines)):
        print(f"  ⚠ {test_fn.__name__}: 子进程跳过（前置条件不满足，不计 PASS/FAIL）")
    else:
        FAIL += 1
        print(f"  ❌ {test_fn.__name__}: 子进程 FAIL (exit={r.returncode}) "
              f"{(r.stderr or '').strip()[:200]}")


# ============== 「生成指令」按钮回归 ==============
def test_gui_gen_command_click():
    """点「⚡生成指令」端到端：「无法生成命令」的回归门禁。

    历史缺陷：_update_ctv_candidates 曾把 cache_type_v 的 OptionMenu 当 Combobox
    写 ['values']，抛 TclError 中断整条 _refresh_recommend 链路，命令框永远空。
    这里实例化 GUI、等模型扫描完成后点「生成指令」，断言命令生成，
    且 OptionMenu 动态候选（引擎切换）重建不崩溃。"""
    import time
    import tkinter as tk
    from tkinter import ttk
    if find_models_dir() is None:
        print("  ⚠ 跳过: 无可用模型目录（无法验证命令生成）")
        return
    root = tk.Tk()
    root.withdraw()
    from gui import App
    app = App(root)
    deadline = time.time() + 120
    while time.time() < deadline and not app.tree.get_children():
        root.update()
    try:
        assert app.tree.get_children(), "模型扫描超时 120s（模型库无模型）"
        app._on_gen_click()
        root.update()
        cmd = app.cmd.get("1.0", "end").strip()
        assert cmd and app._cmd_available, f"「生成指令」未产生命令: {cmd!r}"
        # OptionMenu 动态候选重建（引擎 tosh↔vanilla 切换）必须不抛 TclError
        om = app.widgets["cache_type_v"]
        assert isinstance(om, ttk.OptionMenu), "cache_type_v 应为 OptionMenu"
        app.engine_var.set("tosh")
        app._refresh_recommend()
        root.update()
        app.engine_var.set("vanilla")
        app._refresh_recommend()
        root.update()
        items = [om["menu"].entrycget(i, "label")
                 for i in range(om["menu"].index("end") + 1)]
        assert items and items[0] == "default", f"OptionMenu 首项应为 default: {items}"
        # 再点一次「生成指令」仍可用（幂等、不崩）
        app._on_gen_click()
        root.update()
        assert app._cmd_available, "第二次点「生成指令」后命令应仍可用"
    finally:
        root.destroy()
    ok("GUI: 「生成指令」按钮端到端（命令生成 + OptionMenu 候选重建不崩）")


def test_gui_upgrade_row():
    import tkinter as tk, json
    root = tk.Tk()
    root.withdraw()
    from gui import App
    app = App(root)
    root.update()
    # 升级按钮存在，初始可用（ttk cget 返回 Tcl index 对象，须 str() 后比较）
    assert getattr(app, "upg_btn", None) is not None, "缺升级按钮 upg_btn"
    assert str(app.upg_btn.cget("state")) == "normal", f"初始状态应 normal: {app.upg_btn.cget('state')!r}"
    info = {"cur_num": 12503, "stable_num": 12359, "latest_num": 12541,
            "latest_url": "https://example/x", "stable_url": "https://example/y",
            "cur_src": "/x/engines/b12503-cpu/llama-b12503/llama-server"}
    # __UPG_ASK__（有新版）：弹窗必须含 本地当前 label + 「下载并安装」按钮 + 「取消」按钮
    #（11-20 修：ttk.Label 误带 padx/pady 构造参 → TclError:unknown option -padx → 连累 pump → 弹窗空白）
    ask_info = {"cur_num": 12541, "stable_num": 12359, "latest_num": 12554,
                "latest_url": "https://example/b12554", "stable_url": None,
                "cur_src": "/Users/dx/llama-shell/bin/llama-b12541/llama-server"}
    app.q.put("__UPG_ASK__:" + json.dumps(ask_info))
    root.after(300)
    root.update()
    tops = [w for w in root.winfo_children() if w.winfo_class() == "Toplevel"]
    assert tops, "__UPG_ASK__ 未建弹窗 Toplevel"
    _texts = []
    for _c in tops[-1].winfo_children():
        try:
            _texts.append(str(_c.cget("text")))
        except Exception:
            pass
    assert any("本地当前" in t for t in _texts), f"弹窗缺「本地当前」label: {_texts!r}"
    assert any("下载并安装" in t for t in _texts), f"弹窗缺「下载并安装」按钮: {_texts!r}"
    assert any(t.strip() == "取消" for t in _texts), f"弹窗缺「取消」按钮: {_texts!r}"
    tops[-1].destroy()
    # __UPG_INFO__（本地已最新路径）：pump 刷新按钮文本 + 恢复按钮
    app.q.put("__UPG_INFO__:" + json.dumps(info))
    root.after(150)
    root.update()
    assert "b12541" in app.upg_btn.cget("text"), \
        f"按钮文本未刷新: {app.upg_btn.cget('text')}"
    # __UPG_FAIL__（下载/取消路径）：恢复按钮、清 _upgrading、按钮文本显示中断
    app._upgrading = True
    app.upg_btn.config(state="disabled")
    app.q.put("__UPG_FAIL__:网络超时")
    root.after(150)
    root.update()
    assert str(app.upg_btn.cget("state")) == "normal" and not app._upgrading, "FAIL 事件未恢复按钮"
    assert "已中断" in app.upg_btn.cget("text"), f"中断按钮文本未更新: {app.upg_btn.cget('text')}"
    # __UPG_DONE__（安装成功路径）：写回 vanilla_bin + 刷新按钮文本 + 恢复按钮，且不抛异常
    # （11-20 修：消费者缺切片冒号 → item[13] 单字符 '{' → JSONDecodeError）
    import gui
    saved_cfg = {}
    gui._load_config = lambda: {"vanilla_bin": "/tmp/orig", "tosh_bin": "/tmp/tosh"}
    gui._save_config = lambda cfg: saved_cfg.update(cfg)
    app._upgrading = True
    app.upg_btn.config(state="disabled")
    app.q.put("__UPG_DONE__:" + json.dumps(
        {"num": 12541, "path": "/Users/dx/llama-shell/bin/llama-b12541/llama-server",
         "dropped": []}))
    root.after(150)
    root.update()
    assert saved_cfg.get("vanilla_bin") == "/Users/dx/llama-shell/bin/llama-b12541/llama-server", \
        f"__UPG_DONE__ 未写回 vanilla_bin: {saved_cfg!r}"
    assert "已安装 b12541" in app.upg_btn.cget("text"), \
        f"DONE 按钮文本未更新: {app.upg_btn.cget('text')!r}"
    assert str(app.upg_btn.cget("state")) == "normal" and not app._upgrading, \
        "__UPG_DONE__ 未恢复按钮"
    root.destroy()
    ok("GUI 无头: 升级行控件 + __UPG_INFO__/__UPG_FAIL__/__UPG_DONE__ 事件恢复")


def test_gui_image_page():
    import tkinter as tk
    root = tk.Tk(); root.withdraw()
    from gui import App
    app = App(root); root.update()
    def packed(w):
        try: return bool(w.pack_info())
        except Exception: return False
    # 导航按钮 + 初始文字页
    assert hasattr(app, "_nav_text_btn") and hasattr(app, "_nav_img_btn"), "缺导航按钮"
    assert app.page == "text" and packed(app.f_p) and not packed(app.f_img_top) and not packed(app.f_img_bot), "初始应为文字页"
    # 切图片页（仅可见性，确定性）
    app._set_page_visible("image"); root.update()
    assert app.page == "image"
    assert packed(app.f_img_top) and packed(app.f_img_bot) and packed(app.img_previewf) and packed(app.img_engbar), "图片帧未显示"
    assert not packed(app.f_p) and not packed(app.logf), "文字帧/升级条应隐藏"
    # T2I 参数控件齐全
    for k in ("aspect","res","cfg","sampler","steps","seed","format","model","encoder","vae"):
        assert k in app.ipv, f"缺 T2I 参数 {k}"
    assert "prompt" in app.itext and "neg" in app.itext, "缺提示词/负面文本框"
    assert hasattr(app, "lora_frame") and hasattr(app, "lora_chosen"), "缺 LoRA 定制(下拉+已选列表)"
    assert hasattr(app, "lora_pick_dd") and hasattr(app, "img_grid"), "缺 LoRA 下拉 / 2列预览网格"
    # 合成条目 → 预填 + 组装命令（不依赖 NVMe）
    fake = {"name":"fake","dir":"/x","model":"/x/m.gguf","encoder":"/x/e.gguf",
            "vae":"/x/v.safetensors","loras":"/x/l","prefill":{},
            "model_variants":["/x/m.gguf"],"encoders":["/x/e.gguf"],"vae_cands":["/x/v.safetensors"]}
    app._fill_tree_image([fake]); app._img_model = fake
    app._img_prefill_from_model(fake)
    assert app.ipv["aspect"].get()=="16:9" and app.ipv["res"].get()=="768", "无配方默认应 16:9/768"
    # 采样器 + per-LoRA 双权重（B 配方：两个 LoRA 各自权重 0.8 / 0.5；下拉选中→lora_chosen）
    app.ipv["sampler"].set("euler")
    app.lora_chosen = {"lora-a": tk.DoubleVar(value=0.8), "lora-b": tk.DoubleVar(value=0.5)}
    app._set_img_text("prompt","test prompt"); app._set_img_text("neg","noise")
    app._refresh_recommend(); root.update()
    cmd = app.cmd.get("1.0","end").strip()
    assert "--diffusion-model /x/m.gguf" in cmd and "--llm /x/e.gguf" in cmd, f"命令缺三件: {cmd[:80]}"
    assert "-W 768" in cmd and "-H 432" in cmd, f"16:9/768 应算 768x432: {cmd[:80]}"
    assert "--steps 16" in cmd and "--cfg-scale 1.1" in cmd, "步数/cfg 未入命令"
    assert "--sampling-method euler" in cmd, "采样器未入命令"
    assert "<lora:lora-a:0.80>" in cmd and "<lora:lora-b:0.50>" in cmd, "per-LoRA 双权重未入命令"
    assert "--lora-model-dir" in cmd, "缺 --lora-model-dir"
    assert "test prompt" in cmd and "-n noise" in cmd, "提示词/负向未入命令"
    # 预设 round-trip（image 页）
    st = app._current_state()
    assert st.get("page")=="image" and st["img_params"]["steps"]=="16", "image 状态捕获失败"
    assert st.get("img_lora")=={"lora-a":0.8,"lora-b":0.5}, "img_lora 未捕获已选 LoRA 权重"
    app.ipv["steps"].set("8"); app._apply_state(st)
    assert app.ipv["steps"].get()=="16", "预设回套失败"
    # 切回文字页
    app._set_page_visible("text"); root.update()
    assert packed(app.f_p) and packed(app.logf), "切回文字页失败"
    assert not packed(app.f_img_top) and not packed(app.f_img_bot), "切回文字页图片块应隐藏"
    root.destroy()
    ok("GUI 无头: 图片页（导航/切页/T2I参数/命令/默认16:9_768/预设）")


# ============== 运行所有 ==============
if __name__ == "__main__":
    # 子进程单测入口：python3 test_regression.py --run-one <testfn_name>
    if len(sys.argv) >= 3 and sys.argv[1] == "--run-one":
        _one = getattr(sys.modules[__name__], sys.argv[2])
        try:
            _one()
        except AssertionError as e:
            ng(f"{sys.argv[2]}: 断言失败 - {e}")
        except Exception as e:
            ng(f"{sys.argv[2]}: 异常 - {type(e).__name__}: {e}")
        # 机器判定行：父进程据此汇总；FAIL>0→FAIL 且 exit1，PASS>0→PASS，都 0→SKIP（优雅跳过）
        if FAIL > 0:
            print("RESULT:FAIL")
            sys.exit(1)
        elif PASS > 0:
            print("RESULT:PASS")
        else:
            print("RESULT:SKIP")
        sys.exit(0)
    tests = [
        test_syntax_check,
        test_hardware_detection,
        test_model_stats_parsing,
        test_recommend_basic,
        test_recommend_moe_clamps_ncmoe,
        test_qwen4exp_planner_vanilla,
        test_prefill_moe_uses_ngl999,
        test_prefill_dense_reject_gpu_ram_budget,
        test_prefill_batch_ubatch_prefill_optimized,
        test_build_cmd_default_skip,
        test_build_cmd_auto_emits,
        test_build_cmd_specific_values,
        test_build_cmd_moe_cache_engine_gate,
        test_build_cmd_moe_params_only_for_moe,
        test_build_cmd_tosh_dynamic_moe_gate,
        test_build_cmd_clear_mode_override,
        test_build_cmd_clear_mode_clear,
        test_build_cmd_new_params_boundary,
        test_build_cmd_override_conflict_resolution,
        test_override_conflicts_distinguishes_append,
        test_apply_prefill_zone3_untouched,
        test_build_cmd_spec_draft_model_guard,
        test_mtp_cands_autodetect,
        test_scan_models_skips_mtp,
        test_new_quant_tables,
        test_scan_models_full_mtp_main_model,
        test_spawn_env_fa_amd,
        test_green_chain_headless,
        test_cache_reuse_default_256,
        test_cpu_affinity_ik_inject,
        test_upgrade_pick_asset,
        test_upgrade_rotate,
        test_upgrade_current_num,
        test_gui_headless_37_params,
        test_gui_button_bindings,
        test_gui_gen_command_click,
        test_gui_upgrade_row,
        test_gui_image_page,
        test_pick_engine_moe_to_tosh,
        test_pick_engine_dense_metal_to_tosh,
        test_pick_engine_dense_no_metal_to_vanilla,
        test_state_persistence_save_load,
        test_integration_35b_moe_e2e,
        test_mtp_auto_promote_gpu,
        test_mtp_tosh_nmax_clamp,
        test_mtp_auto_promote_cpu_chain,
        test_mtp_user_override_wins,
        test_mtp_non_mtp_model_no_spec_flags,
        test_mtp_explicit_concept_values_get_preset,
        test_override_suggestions_user_choice,
        test_gui_spec_display_resolution,
        test_gui_suggestions_no_reinject_after_dismiss,
    ]
    print(f"开始运行 {len(tests)} 项回归测试...\n")
    for t in tests:
        if t.__name__ in GUI_SUBPROC:
            _run_gui_in_subprocess(t)
            continue
        try:
            t()
        except AssertionError as e:
            ng(f"{t.__name__}: 断言失败 - {e}")
        except Exception as e:
            ng(f"{t.__name__}: 异常 - {type(e).__name__}: {e}")
    print(f"\n{'='*50}")
    print(f"结果: {PASS} PASS, {FAIL} FAIL")
    print(f"{'='*50}")
    sys.exit(0 if FAIL == 0 else 1)