# 参与贡献指南（CONTRIBUTING）

欢迎加入 **VoxGuard**（AI 伪造语音可解释检测系统）期末小组！本仓库采用轻量高效的 **Agentic Workflow**：**以 Issue 驱动分工、AI Agent 辅助开发、CI 保障基本质量、绿灯即自行合并到 `main`（免人工 Review 卡顿）**。

---

## 1. 环境准备

### 基础工具（所有成员）
- **Git** 2.30+
- **GitHub CLI (`gh`)**：用于查看 Issue、提交 PR、运行协作脚本（安装后执行 `gh auth login`）
- **Node.js 20+**：用于运行 `scripts/workflow.mjs`（以及前端开发，如选用 Web 前端）
- **Python 3.10+**（推荐 3.11 + `uv` 或 `venv`）与 `ffmpeg`

### 首次克隆与初始化

```bash
git clone https://github.com/Palind-Rome/voxguard.git
cd voxguard
make setup
```

`make setup` 会自动配置本地 Git Hooks（`.githooks/commit-msg`）以检查提交信息格式，零额外依赖。

---

## 2. 日常开发 5 步走

### 第 1 步：查看自己的任务
运行以下命令查看分配给你的 Issue 以及哪些已经 `status:ready`（可直接开工）：

```bash
node scripts/workflow.mjs my-issues
```

你也可以直接把下面这句话发给你的 AI 编程助手（Antigravity / Claude Code / Codex / Cursor）：
> 「请阅读 `AGENTS.md` 和 `.agents/skills/voxguard-issue-workflow/SKILL.md`，查看我名下处于 `status:ready` 的 Issue，领取并帮我完成开发、本地测试和提交 PR。」

或者先生成一份结构化任务简报（写入 `.local/agent-task.md`）：

```bash
node scripts/workflow.mjs brief <ISSUE编号>
```

### 第 2 步：标记开工并切出特性分支

```bash
# 将 Issue 状态切换为进行中
node scripts/workflow.mjs status <ISSUE编号> ready in-progress

# 从最新 main 切出分支
git checkout main && git pull origin main
git checkout -b feat/<ISSUE编号>-short-desc
```

分支命名建议：`feat/<编号>-简述`、`fix/<编号>-简述`、`docs/<编号>-简述`、`exp/<编号>-简述`。

### 第 3 步：编码与本地自测

只在自己负责的模块目录内开发，接口以 [docs/api-contract.md](docs/api-contract.md) 为准。**注意：源码注释、docstring 与 `README.md` 请一律使用英文**，方便最终课程交付。完成后运行对应检查：

```bash
make check-docs       # 文档与协作脚本检查
make check-python     # Python ruff 代码检查 + pytest 单元测试
make check-web        # 前端类型检查与构建（如有独立前端）
```

提交信息请遵守 Conventional Commits 格式：

```text
feat(features): add LFCC extractor preserving 4-8kHz linear resolution
feat(models): implement Wav2Vec2 XLS-R + AASIST detector
exp(eval): benchmark In-the-Wild cross-corpus EER and min t-DCF
docs(report): draft Survey and Problem Statement chapters
```

### 第 4 步：提交 PR（自动关联关闭 Issue）

```bash
git push -u origin HEAD
gh pr create --fill
```

请在 PR 描述第一行保留 `Closes #<ISSUE编号>`（PR 模板已自带），如果有 AI 协助请添加 `agent:assisted` 标签。

### 第 5 步：CI 变绿后，**自己直接合并到 `main`！**

本项目的核心协作原则是**高效推进、绝不互相阻塞**：
- **不需要找别人 Code Review 或等批准**。
- 只要 PR 页面上的 **CI 检查全部通过（绿勾）**，即可直接点击 GitHub 上的 **Squash and merge**（或运行 `gh pr merge --squash --delete-branch`）合入 `main`。
- 合并完成后，运行下游依赖刷新，解锁下一阶段 Issue：

```bash
node scripts/workflow.mjs unlock <刚关闭的ISSUE编号>
```

---

## 3. 协作小贴士

- **别直接 `git push` 到 `main`**：统一走「分支 → PR → CI 绿灯 → 自主合并」，既保证主干永远可演示，又不耽误开发速度。
- **切勿提交数据集和大权重**：原始数据集放在本地 `data/`（已加入 `.gitignore`），模型大权重放在 `checkpoints/`（已加入 `.gitignore`），仅将精选答辩小样例（`samples/`）与实验汇总图表/CSV 纳入 Git。
- **遇到跨模块字段调整**：在群里同步一声，并在同一 PR 中更新 [docs/api-contract.md](docs/api-contract.md)。
- 完整自动化流程、标签体系与脚本说明见 [docs/workflow.md](docs/workflow.md)。
