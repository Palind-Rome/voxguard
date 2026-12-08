# 轻量 Agentic 协作流程（Workflow）

本流程针对**3 人高效并行、答辩展示优先、全英文交付**的语音识别期末项目做了极致减负：

> **核心原则**：**Issue 清晰解耦 + 依赖自动追踪 + CI 自动兜底 + 绿灯即自主合并（免 Review 阻塞）**。

---

## 1. 标签体系

标签定义统一维护在 [.github/labels.json](../.github/labels.json)：

| 分类 | 标签 | 含义 |
| --- | --- | --- |
| **类型** (`type:*`) | `type:feature`, `type:bug`, `type:task`, `type:docs`, `type:experiment` | 任务性质（单选） |
| **模块** (`area:*`) | `area:data`, `area:models`, `area:explain`, `area:eval`, `area:demo`, `area:docs`, `area:infra` | 负责目录与模块 |
| **优先级** (`priority:*`) | `priority:p0`, `priority:p1`, `priority:p2` | 紧急程度（p0 为主干关键路径） |
| **状态** (`status:*`) | `status:ready`, `status:in-progress`, `status:blocked` | 当前任务状态（互斥；Issue 关闭后自动清除） |
| **AI 标记** | `agent:assisted` | 标记由 AI Agent 协助完成的 PR |

---

## 2. 任务依赖图（DAG）与自动解锁

1. **Wave 1（首批可立即开工）**：每位成员都有无前置依赖的 `status:ready` Issue，第一天即可三线并行推进。
2. **Wave 2 / Wave 3（后续任务）**：初始标记为 `status:blocked`，通过 GitHub 原生 `blocked_by` / `blocking` 关联上游。
3. **完成与解锁**：PR 合并到 `main` 并通过 `Closes #编号` 自动关闭 Issue 后，执行：
   ```bash
   node scripts/workflow.mjs unlock <刚关闭的ISSUE编号>
   ```
   前置依赖全部关闭的下游 Issue 会自动从 `status:blocked` 切换为 `status:ready`。

---

## 3. 完整端到端开发周期

```mermaid
flowchart LR
    A["1. 查看任务<br/>workflow.mjs my-issues"] --> B["2. 标记开工<br/>status: ready -> in-progress"]
    B --> C["3. 切分支开发与自测<br/>feat/编号-简述"]
    C --> D["4. 提交 PR<br/>Closes #编号"]
    D --> E{"5. GitHub CI<br/>是否绿灯?"}
    E -- "失败" --> C
    E -- "通过" --> F["6. 自行 Squash Merge<br/>合入 main (免 Review)"]
    F --> G["7. 解锁下游<br/>workflow.mjs unlock 编号"]
```

---

## 4. 协作脚本速查（`scripts/workflow.mjs`）

| 命令 | 作用 |
| --- | --- |
| `node scripts/workflow.mjs my-issues` | 查看当前登录 GitHub 账号名下的开放 Issue 与前置依赖 |
| `node scripts/workflow.mjs board` | 查看全组 3 人的任务看板（按状态与模块汇总） |
| `node scripts/workflow.mjs brief <编号>` | 读取 Issue 正文、依赖与验收标准，生成 `.local/agent-task.md` 喂给 AI Agent |
| `node scripts/workflow.mjs status <编号> <旧> <新>` | 安全切换 `status:*` 标签（如 `ready in-progress`） |
| `node scripts/workflow.mjs unlock <编号>` | 检查指定已关闭 Issue 的下游依赖，自动解锁就绪任务 |
| `node scripts/workflow.mjs sync-labels` | 从 `.github/labels.json` 同步仓库标签 |
| `node scripts/workflow.mjs sync-assignees` | 成员接受协作者邀请后，根据正文负责人自动补全 GitHub Assignee |

---

## 5. CI/CD 设计说明

1. **`.github/workflows/ci.yml`**：基于 `dorny/paths-filter` 按修改目录触发，只跑相关检查（`docs` ~10s、`python` 仅安装轻量 CPU 依赖跑 `ruff` + `pytest`、`web` 仅在存在 `web/package.json` 时构建）。
2. **`.github/workflows/issue-automation.yml`**：Issue 关闭时自动清理 `status:*` 标签，添加新 `status:*` 标签时自动移除互斥旧标签。
