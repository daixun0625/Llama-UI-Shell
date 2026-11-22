# llama-shell v0.2 — 三引擎 + 文生图页 + MTP 引擎感知

> 轻量级 **Tkinter** GUI，封装 **llama.cpp 三引擎**（vanilla / ToshLLM / ik_llama.cpp）+ **本地文生图**（ToshLLM `sd-cli`）。模型浏览、硬件感知自动参数推荐、按模型持久化配置、文生图 LoRA 标签、联网升级。纯 Python、零第三方依赖，`python3 gui.py` 即跑。

---

## ⬆️ v0.2 相对 v0.1 新增

### 三引擎（默认 ik）
- **ik_llama.cpp**（纯 CPU AVX2，本机 35B MoE 最快）为**初始默认**；vanilla（llama.cpp，Metal/CPU 自动探测）与 **ToshLLM**（Metal GPU）可切换。
- 引擎栏三路径各自**可编辑控件**（vanilla / tosh / ik）；联网升级、切页自动刷新二进制，无需重启。
- ik 引擎自动**剥除其不支持的旗标**（`-ngl` / `--agent` / `--cache-reuse`）。

### 文生图（T2I）页
- 新增「图片」页：**文字 / 图像**双页切换；z-image-turbo 出图；**LoRA 多选 + 权重滑杆** + `<lora:名:权重>` 提示词标签 + `--lora-model-dir`；**进度条**（`sd-cli` `CUR/TOT` 解析）；缩略查看 / 删除 / 另存。
- 模型库**双目录隔离**（文字 `…/models`、图片 `…/models/image/`）+ 跨页扫描竞态保护（切页不误填对方列表）。

### MTP / 投机解码：引擎感知 + 自动判 MTP 头
- `spec-type` 下拉用**引擎无关概念**（`mtp` / `ngram-simple` / `ngram-cache`）；`build_command` 按引擎翻译：ik → `mtp:n_max=1,p_min=0.0`、vanilla/tosh → `draft-mtp`（各引擎合法名不同）。
- **自动判 MTP 头**：读 gguf `mtp_layers`（`nextn_predict_layers`）；无内嵌头且未配独立 MTP 文件（`-md`）时选 `mtp` → **自动降级 off + 提示**，防崩。
- 两条路径：内嵌头（如 Qwen3.8-27B / Ornith）单发 `--spec-type`；独立 MTP 文件（如 `mtpdraft-ornith`）走 `--spec-draft-model`；无头模型可用 `ngram-*`（不需头）。

### 文本页 `--lora` 控件（仅 vanilla）
- ② 区 `--lora LoRA 适配器` 下拉（自动扫同目录 `*lora*.gguf`）；**仅 vanilla 引擎生效**，ik/tosh 自动剥掉 + 提示（ik fork 对 inkling2_loop 的 LoRA embedding 校验不过）。

### 模型库列表
- 第 1 列改显示**文件名**（永远带量化，如 `Inkling-2-Mini-Uncensored-AD-Q4_K`）。
- 新增**类型列**：`MoE3B` / `MoE4B` / `dense`，内嵌 MTP 头叠加 `·MTP`（如 `dense·MTP`、`MoE3B·MTP`）。
- LoRA / MTP draft / mmproj / clip / whisper 文件进 SKIP，不进主模型库。

### 默认参数（对所有模型统一）
- `-t` 线程默认 **8**；`cache-ram` 默认 **8192**；`jinja` 默认 **on**；`reasoning`（思考）默认 **off**；agent / flash-attn / jinja 预填 on。

### 联网升级
- llama.cpp 按 build（bXXXX 夜标签）下载 macOS 预编译件自动升级；引擎二进制升级后刷新免重启。

---

## 🧪 质量保证
```bash
python3 test_regression.py   # 回归门 33/0 PASS（图片页 / 三引擎 / 升级事件 / 无头 GUI / 状态持久化 / E2E）
```

---

## 🚀 快速上手
```bash
python3 gui.py
# 首次运行弹窗引导配置：models_dir（文字模型库）、图片模型库、三引擎二进制路径
# macOS 桌面快捷方式：~/Desktop/llama-shell.app（原生 .app bundle，双击即启）
```

## 📁 配置文件
| 文件 | 作用 |
|------|------|
| `llama-shell-config.json` | 全局路径（模型库、图片模型库、三引擎二进制） |
| `gui_state.json` | 按模型持久化（参数、override、引擎、端口） |
| `gui_presets.json` | 跨模型预设（可导出/导入/另存为，图片页配方自动注入） |

---

## ⚠️ 已知限制
- **MiniMax-H3-Image**：当前 ToshLLM build（master-920）`get sd version` 检测不过 → H3 出图暂不可用（等上游 stable-diffusion.cpp 支持后升级）。
- **inkling2-mini LoRA**：仅 **vanilla** 引擎可叠（ik fork 报 `token_embd.weight` 形状错）；需架构匹配的基座。
- 本机 Intel i5-12400F + AMD RX 6600 XT 8GB + 32GB RAM 实测；其它硬件按 GUI 顶部硬件监控调整。

---

## 📄 许可证
MIT License — 代码完全开源；二进制 `llama.cpp` / `ToshLLM` / `ik_llama.cpp` 遵循各自上游协议。

> **一句话定位**：给「想跑本地大模型 + 文生图、不想折腾参数、要三引擎对比、要配置落盘」的开发者/研究者用的**轻量控制台**。
