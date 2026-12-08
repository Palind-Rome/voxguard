# Agent 工作约定

本项目 **VoxGuard**（*VoxGuard: An Explainable Audio Deepfake Detection System Combining High-Frequency Acoustic Artifacts and Self-Supervised Speech Representations*）是一个 3 人协作的「语音识别」课程期末项目（PyTorch + Audio Signal Processing + Explainable AI + Interactive Demo）。

所有开发任务以 GitHub Issue 为唯一事实来源，采用**轻量高效的 Agentic Workflow（自主开发、CI 通过即可自行合并到 `main`，无需等待人工 Review）**。

---

## 1. 开始工作前

1. 按需阅读以下核心文档（不要凭空猜测接口和目录结构）：
   - [CONTRIBUTING.md](CONTRIBUTING.md)（分支、提交、自合并流程）
   - [系统架构设计](docs/architecture.md)（音频流水线、4 组模型方案、可解释性与演示架构）
   - [统一接口契约](docs/api-contract.md)（推理引擎、可解释性模块与 Demo 前后端之间的统一 JSON 协议）
2. 遵循 [Issue 协作 Skill](.agents/skills/voxguard-issue-workflow/SKILL.md) 执行任务领取、状态更新与下游解锁：
   - 确认目标 Issue 处于 `status:ready` 或 `status:in-progress`，且前置依赖（`blocked_by`）均已关闭。
   - 若组员明确指定某个 Issue，直接执行该 Issue；否则优先选择归属当前用户的 `status:ready` Issue。
3. 检查当前 git 工作区状态，保留用户尚未提交的本地更改，切勿覆盖他人目录中无关的文件。

---

## 2. 目录归属与防冲突边界

为保证 3 人 + 多个 AI Agent 高效并行且极少产生合并冲突，请严格在当前 Issue 对应的模块目录内修改：

| 模块 | 目录 | 主要职责与技术栈 |
| --- | --- | --- |
| 数据集与预处理 | `src/voxguard/data/` | 16 kHz 单声道 4 s 窗口、按路径动态读取、ASVspoof 2019 LA / In-the-Wild / 自制 TTS / 失真扰动 |
| 声学特征提取 | `src/voxguard/features/` | MFCC、LFCC（保留 4–8 kHz 高频线性分辨率）、STFT 语谱图 |
| 核心检测模型 | `src/voxguard/models/` | 统一 `BaseDetector` 与模型注册表：LCNN、RawNet2、Wav2Vec 2.0 (XLS-R 300M) / WavLM + AASIST |
| 可解释性与取证 | `src/voxguard/explain/` | Grad-CAM 频谱异常热力图、滑动窗口分段风险时间轴、高频能量取证分析 |
| 推理引擎 | `src/voxguard/inference/` | PyTorch / ONNX 统一推理器、单条 4 s 延迟统计、离线 `mock` 与真实 `live` 双模 |
| 训练与导出脚本 | `training/` | YAML 配置驱动的训练/验证脚本、AMP FP16 混合精度、权重与 ONNX 导出 |
| 实验评测与绘图 | `experiments/` | EER / min t-DCF / AUC-ROC 计算、跨库泛化、失真压测（MP3/8kHz/噪声）与 DET/ROC 图表 |
| 演示后端与前端 | `backend/`, `web/` (或 `app/`) | 交互式答辩 Demo（上传/录音/模型对比/热力图/时间轴/实时攻防与内置样例） |
| 演示样例音频 | `samples/` | 轻量精选答辩样例（真人 vs. 现代 AI / 局部拼接伪造 / 压缩噪声样本，总大小 < 20 MB） |
| 文档与报告 | `docs/` | 架构设计、接口契约、全英文 5 章 Report（`docs/report/`）、答辩 PPT（`docs/slides/`） |

- **接口契约先于实现**：如需变更推理或可解释性返回字段，必须同步更新 [docs/api-contract.md](docs/api-contract.md)，并在 PR 说明中显式标注。
- **双模兼容原则**：推理服务与 Demo 必须支持 `mock` 模式（轻量确定性输出，用于 CI 自动化测试和无权重时的前端并行开发）与 `live` 模式（加载真实 `.pth` / `.onnx` 权重，用于答辩演示与实验采集）。**严禁将 mock 结果伪装成真实模型实验数据**。
- **大文件禁入 Git**：严禁提交原始数据集（ASVspoof 2019 LA、In-the-Wild）或超大权重文件（> 20 MB `.pth` / `.bin` / `.onnx`）到 Git 仓库。大权重统一通过 Hugging Face Hub / GitHub Release / 网盘链接管理并在 `README.md` 提供一键下载脚本。

---

## 3. 编码与课程交付红线

1. **全英文交付要求（硬性红线）**：
   - 所有源代码注释、docstring、CLI 帮助信息、日志输出、**Demo 前端全部界面文案与图表标签**、[`README.md`](README.md) 以及 `docs/report/` 中的最终课程报告，**必须使用规范、地道的英文**。
   - 团队内部协作文档（`AGENTS.md`、`CONTRIBUTING.md`、`docs/workflow.md`、`.github/`、`.agents/`、GitHub Issue 讨论）可使用中文以提高沟通效率；但在通过 `scripts/package_submission.sh` 打包 Canvas 提交压缩包 `ID_name_project.zip` 时会被自动排除，并对压缩包内全部文件做 CJK 中文字符零残留校验。
2. **确定性与可复现性**：
   - 所有训练与评测脚本必须固定随机种子（`seed`），记录关键超参数与硬件耗时，且按路径动态读取音频，严禁将整库波形一次性加载进内存导致 OOM。
   - 音频预处理与特征提取（16 kHz、单声道、4 s 裁切/补齐）必须保证训练、评测与 Demo 推理路径 100% 一致（共用 `src/voxguard/data/` 与 `src/voxguard/features/`）。
3. **测试必须随代码交付**：
   - 新增或修改核心模块时必须补充 `pytest` 单元测试（放入 `tests/`），覆盖前向推理形状、特征维度、EER/min t-DCF 边界条件、Grad-CAM/时间轴输出结构与 API 契约。
   - 单元测试必须在纯 CPU 环境（无 GPU、无外部数据集）下快速通过（合成短正弦波/噪声张量）。
4. **快速失败（Fail Fast）**：
   - 入口处校验音频采样率、空文件、模型名称与权重路径；依赖或权重缺失时立即抛出清晰可读的英文错误信息，严禁静默降级为假结果（除非显式启用 `VOXGUARD_MODE=mock`）。

---

## 4. 提交、PR 与自主合并流程

1. **拉最新 `main` 并建分支**：
   ```sh
   git checkout main && git pull origin main
   git checkout -b feat/<issue编号>-<简短英文描述>
   ```
2. **提交规范**：遵循 Conventional Commits（本地 `.githooks/commit-msg` 自动校验）：
   - `feat(features): add LFCC linear filterbank extractor for 4-8kHz artifacts`
   - `feat(models): implement RawNet2 end-to-end waveform detector`
   - `exp(eval): add MP3 64kbps and 8kHz telephony robustness benchmark`
   - `docs(report): complete Performance Evaluation chapter and DET curves`
3. **本地验证**：提交前运行改动模块对应的检查命令（见 `Makefile`），确保全部通过：
   ```sh
   make check-docs
   make check-python
   make check-web
   ```
4. **创建 PR 并自主合并**：
   - 正文首行包含 `Closes #<编号>`，建议添加 `agent:assisted` 标签，贴出实际验证命令与结果。
   - **不需要等待他人 Code Review！** 只要 GitHub Actions CI 全部变绿，组员（或在用户明确授权下的 Agent）即可直接执行 **Squash and merge** 并删除分支：
     ```sh
     gh pr merge <PR编号> --squash --delete-branch
     ```
5. **合并后解锁下游**：确认 PR 已合并且 Issue 自动关闭后，立即运行：
   ```sh
   node scripts/workflow.mjs unlock <编号>
   ```
