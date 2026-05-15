# 比赛项目架构与落地路线图

最后更新：2026-05-14

## 0. 当前答辩入口

当前前后端演示、固定操作步骤、验收口径与回退方案，统一以 [DEMO_RUNBOOK.md](/data/zyq/qianliyan/DEMO_RUNBOOK.md) 为准。

这意味着：

- Web 工作台主链怎么演示
- 发布计划主链怎么演示
- 结果页怎么验收
- coverage / plan tick / package index 这些 CLI 如何作为兜底证明链

都不再依赖聊天记录临时回忆，而是以该 runbook 固化。

当前新增的固定验收入口：

- `app/strong_sample_acceptance_main.py`

它用于把三类强样例收成统一的仓库内验收基线，稳定输出：

- route 决策
- 检索摘要
- section -> evidence 映射
- reviewer 结果
- 导出 package 路径
- `acceptance_index.html`

## 1. 项目定义

本项目的最终定位不是“做一个泛化聊天机器人”，也不是“做一个规则能跑通的工作流 Demo”，而是交付一套：

- 面向吉康环境市场推广场景
- 以公众号图文内容为核心产物
- 以多智能体协作为主要编排方式
- 以上层对话式能力壳作为演示入口
- 以真实外部采集 + 企业知识库 RAG + 真实 LLM 生成作为核心能力

的一体化 AI 智能内容生产系统。

一句话主链：

`发布计划 / 对话输入 -> 多智能体路由 -> 外部采集 + 内部RAG -> 规划 -> 研究 -> 综合 -> 写作 -> 审核 -> 定稿导出 -> 定时执行`

---

## 2. 赛题评分口径的正确理解

比赛真正会被评分的，不是“像不像 Coze”，而是下面 5 条主线是否形成闭环：

1. 计划与调度
- 支持按主题、时间节点设定发布计划
- 自动拆分任务并触发后续流程

2. 外部信息获取与处理
- 抓取行业新闻、政策、技术动态
- 去重、摘要、结构化提取
- 信息源覆盖达到 5 个及以上

3. RAG 增强生成
- 融合吉康内部知识与外部最新信息
- 让内容既“新”，又“像吉康”

4. 内容生成与评估
- 输出标题、正文、配图建议
- 对可读性、专业性进行基础评估
- 给出修改建议

5. 自动触发与执行稳定性
- 到点触发生成
- 避免延迟和漏触发

结论：

- `多智能体` 是实现方式，不是评分目标本身
- `对话入口` 是体验层和演示层，不是唯一主线
- `计划 / 抓取 / RAG / 生成 / 评估 / 调度` 才是比赛必须做实的主链

---

## 3. 架构原则

### 3.1 认知决策做成 Agent，确定性执行做成 Tool / Service

应做成 Agent 的：

- `ConversationAgent`
- `CapabilityRouterAgent`
- `PublishPlanAgent`
- `PlanningAgent`
- `ResearcherAgent`
- `SynthesizeAgent`
- `WriterAgent`
- `ReviewerAgent`
- `FinalizeAgent`
- 后续可补：`AssetAgent`

不应滥做成 Agent 的：

- `ExternalCollector`
- `SourceRegistry`
- `ExternalDeduper`
- `StructuredExtractor`
- `LocalKnowledgeBaseSearchTool`
- `ExportTool`
- `SchedulerService`
- `PublishPlanStore / RunHistoryStore`

原因：

- Agent 负责理解、判断、取舍、生成
- Tool / Service 负责确定性执行、存储、调度、导出

### 3.2 正式演示路径必须真实优先

项目必须避免这类假达标：

- 规则模板冒充内容生成
- mock 检索冒充真实外部信息
- pytest 全绿被误认为内容质量达标

正式演示路径应默认理解为：

`真实 LLM 规划 -> 真实外部采集 -> RAG 融合 -> 真实 LLM 写作 -> 质量评审 -> 最终导出`

规则模式和 mock 模式只允许作为：

- 测试兜底
- 凭证缺失时的显式降级
- 离线开发辅助

### 3.3 测试通过不等于内容质量达标

当前仓库测试主要验证：

- 流程契约
- 状态字段
- 路由与工具接线
- 基础内容结构

但比赛真正要求的是：

- 技术术语准确
- 标题与主题强相关
- 正文逻辑清晰
- 品牌调性合理
- 内容能展示给人看

因此必须建立两套验证：

1. `工程验证`
- 单元测试
- 集成测试
- CLI / workflow 回归

2. `内容验证`
- 真实样例验收
- 人工抽查
- LLM 质量评审

当前固定强样例：

- 政策类：`帮我生成一篇热泵政策解读公众号文章`
- 技术类：`低温除湿干化技术在食品加工中的应用`
- 企业类：`吉康环境公司介绍`

当前开发优先顺序：

1. 先把三类强样例的内容质量做深做稳
2. 再补答辩产品层的风险透明与状态展示
3. 最后补计划持久化与自动执行闭环

---

## 4. 目标系统分层

### 4.1 对话与能力路由层

职责：

- 接收自然语言输入
- 判断用户是在问答、建计划、执行计划、看状态、采集 coverage，还是直接要求生成内容
- 像 Coze 一样调能力，但底层仍是本仓库自己的 Agent / Tool / Workflow

核心模块：

- `ConversationAgent`
- `CapabilityRouter`
- `SessionState`
- `CapabilityRegistry`

### 4.2 发布计划与调度层

职责：

- 管理主题、时间节点、内容类型、渠道
- 自动拆分任务
- 到点触发内容工作流

核心模块：

- `PublishPlan`
- `PlannedTask`
- `TaskSplitter`
- `PublishPlanBuilder`
- `SchedulerService`
- `TriggerEngine`

### 4.3 外部情报采集层

职责：

- 抓取政策、技术、行业新闻
- 去重、摘要、结构化
- 输出可解释、可验收的外部证据

核心模块：

- `ExternalCollector`
- `SourceRegistry`
- `ExternalDeduper`
- `StructuredExtractor`
- `TavilyExternalSearchTool`

当前固定来源方向：

- `gov.cn`
- `ndrc.gov.cn`
- `miit.gov.cn`
- `std.samr.gov.cn`
- `chpa.org.cn`
- `gdepi.com`
- `news.cn`

### 4.4 企业知识增强层

职责：

- 检索吉康内部知识
- 与外部证据融合
- 把企业能力、场景、优势、案例注入内容

核心模块：

- `LocalKnowledgeBaseSearchTool`
- `KB ingest / index / vector store`
- 后续建议补：
  - `EvidenceMerger`
  - `EvidenceReranker`
  - `RAGFusion`

### 4.5 多智能体内容主链

职责：

- 规划文章
- 决定检索策略
- 合成章节素材
- 生成正文
- 进行质量审核
- 输出最终交付物

核心模块：

- `PlannerAgent`
- `ResearcherAgent`
- `SynthesizeAgent`
- `WriterAgent`
- `ReviewerAgent`
- `FinalizeAgent`

### 4.6 交付与展示层

职责：

- 输出标题、正文、配图建议、评估结果、修改建议
- 导出可展示的文章包
- 后续接页面展示或演示台

核心模块：

- `GeneratedArticlePackage`
- `ExportTool`
- `cover.svg`
- CLI / session demo entry

---

## 5. 当前仓库的真实完成度

### 5.1 已落地并可继续复用的能力

1. 多智能体内容主链已具备可运行骨架
- `PlannerAgent`
- `ResearcherAgent`
- `SynthesizeAgent`
- `WriterAgent`
- `ReviewerAgent`
- `FinalizeAgent`

2. 对话能力壳已不是空壳
- `ConversationAgent`
- `CapabilityRouter`
- `ConversationIntentClassifier`
- `AskPipeline`
- `SessionState`

3. 发布计划链第一版已可跑通
- `PublishPlanBuilder`
- `TaskSplitter`
- `SchedulerService`
- `TriggerEngine`
- 自然语言已支持：
  - `publish_plan_workflow`
  - `describe_publish_plan`
  - `execute_publish_plan`
  - `inspect_publish_plan_status`

4. 外部采集主链第一版已存在
- `SourceRegistry`
- `ExternalCollector`
- `ExternalDeduper`
- `StructuredExtractor`
- 7 个固定来源方向已注册到来源层：
  - `gov.cn`
  - `ndrc.gov.cn`
  - `miit.gov.cn`
  - `std.samr.gov.cn`
  - `chpa.org.cn`
  - `gdepi.com`
  - `news.cn`

补充说明：

- `gdjikang.com` 与 `chpa.org.cn` 当前已可直接扩成本地 KB 语料。
- `gdepi.com` 当前已完成来源注册与站点探针，但正文采集仍不稳定：
  - 页面是 Nuxt 动态路由
  - 部分模块 JS / 数据链会被 EdgeOne WAF 直接返回 `567`
  - 因此现阶段不能把 `gdepi.com` 视为“已稳定落库的正文知识源”
  - 它仍属于后续需要单独实现的定制采集器缺口

5. 最终交付物结构第一版已落地
- `GeneratedArticlePackage`
- 导出 `markdown`
- 导出 `package json`
- 导出 `cover.svg`

### 5.2 近两轮已补上的关键增强

1. 真实来源 coverage 已可单独演示
- 已支持 coverage 统计
- 已支持命中站点明细
- 已支持 subtype reason 摘要
- 已有专项 CLI：`app/external_coverage_main.py`

2. subtype 判定已进入比赛化方向
- 当前重点 subtype：
  - `policy.notice`
  - `policy.guide`
  - `policy.standard`
  - `industry.news`
  - `event.*`
- 已开始限制把政策新闻误判成标准正文

3. 技术题缺料场景已开始诚实降级
- 当内部 KB 缺少主题直达语料时，不再默认挪用热泵/污泥旧资料硬写陌生题材
- 例如“中药材加工”当前在本地 KB 中仍无直达语料，系统会优先暴露证据不足，而不是伪造主证据
- 当前该链已进一步收口到工作流失败语义：
  - 不再输出一篇看似完成、实则无证据支撑的占位文章
  - CLI / Web 层应优先展示“当前语料不支持该主题”的失败说明
  - `gdjikang.com` 新补入的“医药污泥”类资料，不再被误当成“中药材加工”直达技术证据

3. 真实工作流调试能力已增强
- `WriterAgent` 真实 Spark 路径支持草稿/修复稿调试落盘
- 调试目录位于 `data/exports/debug/writer/<run_id>-<task_id>/`
- 便于定位“英文 planning 泄漏”是模型输出问题还是清洗问题

4. `PlannerAgent` 已补 JSON 截断容错
- 最外层 JSON 抽取
- dangling key 清理
- 结构闭合
- 缺失字段 deterministic fallback 补齐

### 5.3 最近已验证的真实状态

1. 工程验证
- 最近一次全量测试已通过：`135 passed, 3 warnings`

2. 真实内容验证
- 标准题单例近期已复跑到：
  - `planner=spark`
  - `writer=spark`
  - `reviewer=spark`
  - `score=74`
- 但三题正式验收记录仍显示不稳定：
  - 政策题与技术题仍出现 `writer=rules`
  - 标准题历史记录里也出现过 `planner=rules`

结论：

- 仓库已经不是“只有规则 Demo”
- 但距离“真实模式稳定可答辩”还有明显差距

### 5.4 当前真正没完成的主缺口

1. 真实 LLM 主链还不稳定
- `Planner / Writer / Reviewer` 并非每类题目都能稳定走真实模式
- 政策题、技术题、标准题的质量问题不相同，必须分线收紧

2. 内容质量闭环还不够强
- 现在已有 reviewer 评分
- 但还缺“按题型验收”的稳定标准与固定记录

3. 外部采集虽然有 coverage，但还没完全转化成“稳定可写证据”
- 某些站点仍会把政策新闻误判成 `policy.standard`
- subtype 虽然可解释，但还没有充分传进后续写作与摘要链路

4. 计划与调度仍偏 session / memory 态
- `PublishPlanStore`
- `RunHistoryStore`
- 到点自动执行持久化演示
- 这些都还没做完

5. 展示层还未正式开始
- 当前只能导出内容包
- 还没有真正用于答辩展示的页面或控制台演示面板

---

## 6. 当前固定风险

### 风险 1：真实模式并不稳定

现在最大的风险已经不是“没有真实链路”，而是“真实链路在不同题型上不稳定”。

实际暴露的问题包括：

- 政策题：容易被事件信号带偏，或 writer 降级到 rules
- 技术题：容易引入未来文件、弱关联政策、行业活动稿
- 标准题：容易把标准号、正式规程名、条款关系写乱

这意味着：

- 不能只看某一条题目跑通
- 必须按题型分别验收

### 风险 2：pytest 全绿仍可能生成不可展示内容

当前测试可以较好证明：

- 工作流接线正确
- 字段结构基本稳定
- session / capability / external coverage 已经存在

但不能自动证明：

- 正文已经具备公众号可展示质量
- 证据真的被“消化成内容”
- 主证据角色分工已经稳定

### 风险 3：上下文太长导致任务边界混杂

当前项目已同时包含：

- 内容主链
- 外部采集
- 发布计划与调度
- 对话能力壳
- 最终交付物
- 后续展示层

如果继续在同一对话里混做，会出现：

- 需求记忆成本持续上升
- 代码修改目标变散
- 验证口径不清

因此后续必须按模块拆对话，而不是继续把所有工作压在同一个上下文里。

---

## 7. 固定开发顺序

后续开发顺序更新为：

### 第一阶段：内容主链真实质量收口

目标：

- 让 `Planner / Researcher / Synthesize / Writer / Reviewer` 在真实模式下稳定产出可展示内容
- 明确每类题型的证据选择、写作约束、评审标准

本阶段优先做：

- Writer 正文约束继续收紧
- Researcher / Synthesize 主证据角色继续收紧
- Reviewer 问题项回归消除
- 三类题型固定验收记录

### 第二阶段：外部采集第二阶段收口

目标：

- 让 6 站 coverage 不只是“搜到了”
- 而是能稳定输出比赛可验收的结构化外部证据

本阶段优先做：

- 站点级 adapter 规则继续收紧
- subtype / published_at / source_category 误判继续压低
- subtype reason 继续传进 `ResearcherAgent / FinalizeAgent`
- coverage 报告继续答辩化

### 第三阶段：计划持久化与自动执行

目标：

- 把赛题要求的“时间节点自动生成”从 session 能力升级为持久化能力

本阶段优先做：

- `PublishPlanStore`
- `RunHistoryStore`
- scheduler tick CLI / service demo
- due task 执行结果回写

### 第四阶段：对话能力壳继续内化主能力

目标：

- 让用户像用 Coze 一样用自然语言触发仓库里的核心能力
- 但以已做实的后端能力为前提

本阶段优先做：

- 计划相关自然语言能力继续统一
- coverage / full workflow / ask 等能力继续入壳
- 减少必须依赖轻命令的场景

### 第五阶段：展示层与答辩演示

目标：

- 将现有后端能力组织成可演示产物

本阶段优先做：

- 文章包展示
- 计划状态展示
- 来源 coverage 展示
- 质量验收记录展示

---

## 8. 当前必须牢记的项目方向

后续任何开发都不能偏离下面这些原则：

1. 项目要尽量向多智能体靠拢
- 但只把认知决策模块做成 Agent
- 不把确定性工具和服务硬包装成 Agent

2. 规则模式只能做兜底
- 不允许把规则稿冒充正式可展示输出
- 正式验收必须优先看真实模式

3. 测试通过不代表内容达标
- 每个内容优化阶段都必须配真实题目验收

4. 后端主链优先于外壳和页面
- 先做实“计划 / 采集 / RAG / 生成 / 评估 / 调度”
- 再增强演示层

5. 项目要同时满足两条线
- 比赛评分线：功能闭环、真实采集、真实生成、自动执行
- 演示体验线：像 Coze 一样通过对话调能力

---

## 9. 适合新开对话实现的模块划分

为了避免上下文持续膨胀，后续建议按下面 5 个模块分开开新对话。

### 模块 A：内容主链真实质量收口

适合单独开对话，且优先级最高。

当前已完成：

- 主链 Agent 都已存在
- 真实 Spark 已经部分跑通
- Writer 调试落盘已支持
- Planner JSON 截断容错已支持

剩余核心工作：

- 政策题、技术题、标准题分别收紧
- 让 writer 更稳定落主证据实质句
- 让 reviewer 分数真正可抬升

为什么适合单独开对话：

- 这是质量问题最重、验证成本最高的一条线
- 需要集中做“改 prompt / 改 evidence / 跑真题 / 看导出”的闭环

新对话第一句建议：

`我们新开这个对话只做内容主链真实质量收口：先从政策题/技术题/标准题三条验收样例入手，逐个检查 PlannerAgent、ResearcherAgent、SynthesizeAgent、WriterAgent、ReviewerAgent 的真实输出，并以 reviewer 问题项为回归目标继续收紧。`

### 模块 B：外部采集与来源 coverage

适合单独开对话，优先级第二。

当前已完成：

- `SourceRegistry + ExternalCollector + ExternalDeduper + StructuredExtractor`
- 6 站 coverage
- coverage CLI
- subtype reason

剩余核心工作：

- 站点级 subtype 继续压误判
- 结构化字段继续统一
- 让 coverage 直接服务内容写作而不是只用于展示

为什么适合单独开对话：

- 这条线以采集、归一化、规则和证据结构为主
- 和 Writer / Reviewer 的 prompt 迭代耦合较低

新对话第一句建议：

`我们新开这个对话只做比赛化外部采集主链：继续收紧 6 个固定来源的 adapter 规则、字段归一和 subtype reason，并把 coverage 结果更稳定地传给 ResearcherAgent 和 FinalizeAgent。`

### 模块 C：发布计划、调度、持久化

适合单独开对话，优先级第三。

当前已完成：

- `PublishPlanBuilder`
- `TaskSplitter`
- `SchedulerService`
- `TriggerEngine`
- session 内查看/执行/看状态能力

剩余核心工作：

- `PublishPlanStore`
- `RunHistoryStore`
- 自动执行持久化演示
- 到点执行后的状态回写

为什么适合单独开对话：

- 这条线偏状态机、存储和调度
- 与内容质量优化目标不同，拆开后更容易保持边界清晰

新对话第一句建议：

`我们新开这个对话只做发布计划与自动执行：先把 PublishPlanStore 和 RunHistoryStore 落地，再补一个 scheduler tick 演示入口，把 due task 执行和状态回写跑通。`

### 模块 D：对话能力壳

适合单独开对话，优先级第四。

当前已完成：

- `ConversationAgent`
- `CapabilityRouter`
- `SessionState`
- ask / publish plan / describe / execute / inspect status

剩余核心工作：

- 继续把 CLI 轻命令内化成自然语言能力
- 让更多真实工作流能力进入会话壳
- 提升演示时的稳定性和可解释性

为什么适合单独开对话：

- 这条线的重点是路由、会话状态、参数分发
- 容易和内容主链混在一起，拆开更利于控制范围

新对话第一句建议：

`我们新开这个对话只做 ConversationAgent / CapabilityRouter 的能力内化，把已有计划能力、ask 能力和后续 workflow 能力继续往自然语言入口收，但不改内容主链质量逻辑。`

### 模块 E：最终交付物与展示层

适合单独开对话，优先级最后。

当前已完成：

- `GeneratedArticlePackage`
- `markdown/json/cover.svg` 导出

剩余核心工作：

- 展示页面或控制台展示面板
- package 观感优化
- 答辩材料组织

为什么适合单独开对话：

- 这条线依赖前面几条主链先稳定
- 提前做容易反复返工

新对话第一句建议：

`我们新开这个对话只做最终交付物和展示层：基于已有 GeneratedArticlePackage，把文章包、coverage、计划状态和评审结果组织成答辩可展示的输出。`

---

## 10. 推荐的新对话优先级

如果要从现在开始拆对话开发，推荐顺序固定为：

1. 新对话 1：模块 A `内容主链真实质量收口`
2. 新对话 2：模块 B `外部采集与来源 coverage`
3. 新对话 3：模块 C `发布计划、调度、持久化`
4. 新对话 4：模块 D `对话能力壳`
5. 新对话 5：模块 E `最终交付物与展示层`

原因很直接：

- A 决定内容能不能真的拿出去展示
- B 决定外部信息抓取是否符合比赛评分
- C 决定“按时间节点自动生成”是否真正成立
- D 决定体验像不像 Coze
- E 决定最终答辩时呈现得是否完整
