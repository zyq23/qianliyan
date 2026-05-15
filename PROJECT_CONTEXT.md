# 千里眼项目上下文压缩

最后更新：2026-04-21

## 1. 项目目标

这个项目在做一个“可控编排、底层透明”的多 Agent 企业内容生产系统，当前主线是：

- 输入一个结构化内容任务 `TaskCard`
- 经过 `Router -> Planner -> Researcher -> Synthesize -> Writer -> Reviewer -> Finalize`
- 最终得到文章草稿、评审结果和导出文件

当前重点不是“黑盒自动写作”，而是：

- 每一步都有明确输入输出结构
- 先用规则版最小闭环跑通
- 再逐步把关键节点替换成 Spark LLM
- 内部知识库优先走本地可控 RAG

---

## 2. 当前代码结构

### 核心编排

- `app/core/router.py`
  - 规则路由，决定 `internal_only / external_only / hybrid`
- `app/core/orchestrator.py`
  - 串起完整执行流

### Agent

- `app/agents/planner.py`
  - 已有规则版
  - 支持 Spark 可选接入
- `app/agents/researcher.py`
  - 已支持 mock / real tool 切换
  - 已支持按任务类型动态偏好内部文档类型
- `app/agents/synthesizer.py`
  - 已把 plan + internal/external evidence 融成 `WriterMaterialPack`
- `app/agents/writer.py`
  - 已有最小 Writer
  - 支持 Spark 可选接入
- `app/agents/reviewer.py`
  - 已有最小 Reviewer
- `app/agents/finalizer.py`
  - 已能导出 markdown/json

### Schema

- `app/schemas/task_card.py`
  - `TaskCard / RunState / RouteDecision / ContentPlan`
- `app/schemas/evidence.py`
  - `EvidenceItem`
  - 现在已包含 `score / excerpt / published_at / doc_type / doc_subtype`
- `app/schemas/article.py`
  - Writer / Reviewer / Finalizer 相关结构

### RAG

- `scripts/ingest_kb.py`
  - 知识库网页抓取、正文清洗、结构化保存
- `scripts/build_kb_index.py`
  - 从处理后的 KB 构建向量索引
- `app/rag/chunker.py`
  - 切块
- `app/rag/indexer.py`
  - 建索引
- `app/rag/embeddings.py`
  - embedding backend 选择
- `app/rag/vector_store.py`
  - FAISS 向量检索
- `app/tools/real_retrieval.py`
  - Tavily 外部检索 + 本地 KB 检索

### 入口

- `app/main.py`
  - CLI 入口，可直接跑完整工作流

---

## 3. 已完成的主线能力

### 3.1 工作流闭环

完整链路已经打通：

- `Router`
- `PlannerAgent`
- `ResearcherAgent`
- `SynthesizeAgent`
- `WriterAgent`
- `ReviewerAgent`
- `FinalizeAgent`
- `ContentWorkflowOrchestrator`

执行顺序见：

- `app/core/orchestrator.py`

当前 orchestrator 行为：

- 先路由
- 再 planner / researcher / synthesizer / writer / reviewer
- reviewer 不通过时可回退重写
- reviewer 通过后进入 finalize

### 3.2 Spark 接入策略

Spark 已接入：

- `app/llm/spark_client.py`
- `PlannerAgent` 可选用 Spark
- `WriterAgent` 可选用 Spark

关键原则：

- Spark 必须保持 opt-in
- 即使 `.env` 已有 Spark 凭证，也不能默认启用
- 只有显式传 `--use-spark` 时才启用

### 3.3 真实 RAG 已接入

已经从 mock internal KB 升级到真实本地 RAG：

- 本地 KB 文档存放：`data/kb_processed`
- FAISS 索引目录：`data/vector_store`
- 本地检索 Tool：`LocalKnowledgeBaseSearchTool`

本地 RAG 当前已经支持：

- ingest -> clean -> save processed docs
- processed docs -> chunk -> embedding -> FAISS index
- query rewrite
- rerank
- citation excerpt clipping
- document-level dedupe
- stale index signature 校验

### 3.4 外部检索

`TavilyExternalSearchTool` 已接入。

注意：

- 如果 `TAVILY_API_KEY` 缺失或无效，系统会自动降级到 mock external tool
- 所以即使没有 Tavily key，工作流也不会完全卡死

---

## 4. 当前环境约定

### 4.1 Python 环境

项目当前应优先使用这个解释器：

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11
```

不要默认使用：

```bash
/data/zyq/qianliyan/.venv/bin/python
```

因为之前 VS Code 扩展把工作区环境误识别成 `.venv`，导致 `ENOENT`。

### 4.2 依赖配置

项目已规范成 `pyproject.toml`：

- 基础依赖：`pydantic`, `pydantic-settings`, `python-dotenv`
- `dev`
- `ingest`
- `search`
- `rag`
- `rag-semantic`
- `llm`

### 4.3 embedding 运行时选择

当前中文语义检索的推荐路线是：

- 模型：`BAAI/bge-small-zh-v1.5`
- runtime：`fastembed`

不是优先：

- `sentence-transformers + torch`

原因：

- `fastembed + onnxruntime` 更轻、更稳
- 更适合当前服务器环境和本项目的本地 RAG

### 4.4 当前索引状态

当前本地向量索引已经重建完成。

最近一次重建结果：

```text
doc_count = 50
chunk_count = 170
embedding_model = BAAI/bge-small-zh-v1.5
embedding_runtime = fastembed
```

相关文件：

- `data/vector_store/kb.index`
- `data/vector_store/kb_chunks.json`
- `data/vector_store/kb_index_meta.json`

---

## 5. KB ingest 和清洗现状

### 5.1 已完成的网页清洗增强

`scripts/ingest_kb.py` 已经做过几轮增强，当前包括：

- 去导航栏、页头、页尾、侧栏噪音
- 去 breadcrumb
- 去“上一篇 / 下一篇 / 相关阅读 / 最新新闻”
- 去部分详情页块级噪音
  - 主持人
  - 主办单位 / 协办单位 / 承办单位 / 支持单位
  - 电话等模板化内容
- 标题提取增强
- 发布时间提取
- canonical URL 提取
- 内容 hash / fingerprint 去重
- 先扩链再过滤，避免首页被过滤后全站 crawl 直接归零

### 5.2 当前 KB 文档分类能力

现在每篇内部 KB 文档都带：

- `doc_type`
- `doc_subtype`

当前支持：

- `news`
- `event`
- `policy`
- `about`
- `member`
- `internal`

当前已支持的二级类型包括：

- `policy.standard`
- `policy.notice`
- `policy.bid`
- `policy.guide`
- `event.forum`
- `event.annual_meeting`
- `member.service`
- `about.organization`

分类逻辑位置：

- `scripts/ingest_kb.py`

分类规则大体基于：

- URL path
- 标题关键词
- 正文前部关键词
- 详情页优先看标题语义，再看正文补充信号

### 5.3 当前 doc_type 分布

真实 KB 已经回填并重建索引，当前大致分布：

```text
event: 25
policy: 19
news: 3
about: 1
member: 1
internal: 1
```

样例：

- `about`: `委员会简介`
- `member`: `热泵协会会员服务`
- `event`: 多个“论坛成功召开”“年会召开”
- `policy`: 标准、通知、指导意见、招标公告等

---

## 6. ResearcherAgent 当前能力

### 6.1 内部 KB 检索

`ResearcherAgent` 现在会根据任务类型和 `query_intent` 动态偏好内部文档类型。

大致策略：

- 行业趋势 / 政策解读类
  - 优先 `news`, `policy`
  - 如果识别到标准 / 通知 / 招投标 / 指南意图，会进一步优先：
    - `policy.standard`
    - `policy.notice`
    - `policy.bid`
    - `policy.guide`
- 企业介绍 / 产品方案 / 客户价值类
  - 优先 `about`, `member`, `internal`
  - 如果更像企业能力介绍，会更偏：
    - `about.organization`
    - `about`
    - `internal`
  - 如果更像服务 / 会员 / 合作入口，会更偏：
    - `member.service`
    - `member`
- 会议活动类
  - 优先 `event`, `news`
  - 如果识别到论坛 / 年会意图，会进一步优先：
    - `event.forum`
    - `event.annual_meeting`
- 一般任务
  - 宽松使用全部类型

当前 `query_intent` 主要包括：

- `policy_standard`
- `policy_notice`
- `policy_bid`
- `policy_guide`
- `policy_general`
- `event_forum`
- `event_annual_meeting`
- `event_general`
- `company_service`
- `company_capability`
- `general`

### 6.2 real retrieval 当前能力

`LocalKnowledgeBaseSearchTool` 已支持：

- query rewrite
- intent-aware query rewrite
- vector retrieval
- lexical fallback
- rerank
- intent-aware rerank
- snippet clipping
- 根据 `doc_type / doc_subtype` 优先过滤 / 偏好
- 若偏好类型召回为空，则自动回退到全量候选，避免误伤召回

当前 intent-aware rewrite / rerank 额外使用：

- `query_intent`
- `intent_terms`
- `preferred_doc_types`
- 原始 `topic` 保底查询

其中保底规则是：

- 即使做了意图扩写，也必须保留未经修饰的原始 topic 查询，避免召回被长查询完全替代

当前返回结果里已经带：

- `score`
- `excerpt`
- `published_at`
- `doc_type`
- `doc_subtype`

### 6.3 当前 section / evidence 对齐策略链

当前已经把“召回什么证据”与“每节实际使用哪条证据”串成一条相对稳定的链：

- `ResearcherAgent`
  - 先根据 `query_intent` 决定内部检索主偏好
  - 对 `policy_standard / policy_notice / policy_bid / policy_guide` 等意图补 subtype-aware 查询改写
  - 对标准解读这类任务，如果首轮唯一文档不足 3 篇，会触发 adjacent subtype diversity recall
  - 当前标准解读任务的相邻 subtype 扩展目标，优先补：
    - `policy.notice`
    - `policy.guide`
  - 本地 KB 检索层已支持全局：
    - `max_unique_docs`
    - `exclude_urls`
  - 所以 diversity recall 不再只是 agent 外面“手动补召回”，而是可以在 tool 层真正做全局唯一文档约束

- `SynthesizeAgent`
  - 会把 `query_intent` 继续传到 section 选证阶段，而不是只看全文相似度
  - 每节先从对应 source pool 排序，再按“剩余未使用唯一证据数 / 剩余 section 数”动态决定本节证据上限
  - 对 `policy_standard` 的 3 个标准解读 section，当前显式 subtype 顺序偏好是：
    - `标准背景与适用范围` -> `policy.standard`，其次 `policy.notice`
    - `关键要求与实施影响` -> `policy.guide`，其次 `policy.standard`
    - `落地建议与后续关注点` -> `policy.notice`，其次 `policy.guide`，再其次 `policy.standard`
  - 目标不是“每节塞满两条证据”，而是优先保证 section 之间不重复占用同一篇主证据

- `WriterAgent`
  - 规则版写作当前每节只直接落 `section.selected_evidence[0]`
  - 其他已分配证据仍保留在 `WriterMaterialPack` 与文末 `citation_notes`，但不会默认混进正文
  - Spark / LLM prompt 也已明确约束：
    - 每节优先只使用本节第一条证据
    - 只有本节第一条明显不足时，才允许补同节其它 `selected_evidence`
    - 禁止挪用其它章节证据

- `ReviewerAgent`
  - 现在不仅检查标题、结构、结语、参考线索、长度
  - 还会基于 `writer_material_pack.sections` 做 section 级证据一致性 review：
    - 检查每节正文是否提到了本节 `selected_evidence[0]`
    - 检查是否越界提到了别的 section 才有的证据锚点
  - 为避免 mock 数据里多个证据共用同一条 summary 导致误报，跨节检测只使用“外来证据里相对本节证据的独有锚点”

这条链当前在标准解读任务上的稳定目标是：

- `Researcher` 负责把 `policy.standard + policy.notice + policy.guide` 这 3 篇核心证据补齐
- `Synthesize` 负责把这 3 篇证据分配到 3 个 section
- `Writer` 负责每节正文优先只落本节第一条主证据
- `Reviewer` 负责兜底检查“是否遗漏主证据 / 是否越界混用了别节证据”

在真实样例 `热泵安装、维修、存储和运输技术要求标准解读` 上，当前稳定的 section -> primary evidence 分配是：

- `标准背景与适用范围` -> `policy.standard`
- `关键要求与实施影响` -> `policy.guide`
- `落地建议与后续关注点` -> `policy.notice`

---

## 7. CLI 与常用命令

### 7.1 安装

建议始终使用项目解释器：

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 -m pip install -e ".[dev,ingest,search,rag,rag-semantic,llm]"
```

### 7.2 跑测试

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 -m pytest
```

针对当前 doc_type / RAG 主线的关键测试：

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 -m pytest tests/test_ingest_kb.py tests/test_real_retrieval.py tests/test_researcher_agent.py
```

### 7.3 重新 ingest KB

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 scripts/ingest_kb.py --max-pages 50
```

### 7.4 重新构建语义索引

```bash
HF_HOME=/data/zyq/qianliyan/data/model_cache /data/zyq/qianliyan/qianliyan/bin/python3.11 scripts/build_kb_index.py --chunk-size 500 --chunk-overlap 100 --embedding-backend semantic --embedding-model BAAI/bge-small-zh-v1.5 --embedding-device cpu
```

### 7.5 跑完整工作流

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/main.py \
  --topic "低温除湿干化技术在食品加工中的应用" \
  --audience "食品加工企业负责人" \
  --goal "产出一篇兼顾行业趋势与企业方案的公众号文章" \
  --keywords 低温除湿 干化 食品加工 \
  --require-internal \
  --use-real-tools
```

如果要显式启用 Spark：

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/main.py \
  --topic "低温除湿干化技术在食品加工中的应用" \
  --audience "食品加工企业负责人" \
  --goal "产出一篇兼顾行业趋势与企业方案的公众号文章" \
  --keywords 低温除湿 干化 食品加工 \
  --require-internal \
  --use-real-tools \
  --use-spark
```

---

## 8. .env 相关约定

配置从 `.env` 读取，定义见：

- `app/config.py`

重点变量：

```env
APP_ENV=development
APP_LOG_LEVEL=INFO

AGENT_USE_SPARK=false
AGENT_USE_REAL_TOOLS=false

TAVILY_API_KEY=...

KB_PROCESSED_DIR=./data/kb_processed
VECTOR_STORE_DIR=./data/vector_store
EXPORTS_DIR=./data/exports
KB_EMBEDDING_BACKEND=semantic
KB_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
KB_EMBEDDING_DEVICE=cpu

SPARK_APP_ID=...
SPARK_API_KEY=...
SPARK_API_SECRET=...
SPARK_API_BASE=wss://spark-api.xf-yun.com/v4.0/chat
SPARK_MODEL=4.0Ultra
SPARK_TEMPERATURE=0.4
SPARK_MAX_TOKENS=2048
SPARK_UID=qianliyan-cli
```

说明：

- 一般不需要给 `.env` 的值加双引号
- 只有值里确实有空格或特殊字符时才考虑引号
- 即使 `.env` 已填 Spark，也不会自动启用 Spark；仍需显式 `--use-spark`

---

## 9. 关键测试现状

当前已有并应重点关注的测试：

- `tests/test_router.py`
- `tests/test_planner_agent.py`
- `tests/test_researcher_agent.py`
- `tests/test_synthesize_agent.py`
- `tests/test_writer_agent.py`
- `tests/test_reviewer_agent.py`
- `tests/test_finalizer_agent.py`
- `tests/test_orchestrator.py`
- `tests/test_ingest_kb.py`
- `tests/test_real_retrieval.py`
- `tests/test_rag_pipeline.py`

当前以下主线测试已通过：

- `doc_type / doc_subtype` 分类
- `ResearcherAgent` 的 `query_intent -> subtype 偏好`
- real retrieval 的 intent-aware rewrite / rerank

针对最近 4 个“收紧点”，当前已经有对应的定向测试目标：

- `Researcher` 侧：标准解读任务的相邻 subtype diversity recall
  - 目标：
    - `policy_standard` 首轮主召回后，能继续补到相邻 subtype
    - diversity query / intent terms / doc_types / `exclude_urls` 按预期下发
    - 最终内部证据能稳定扩到 3 个唯一 URL
  - 关键测试：
    - `tests/test_researcher_agent.py::test_researcher_agent_expands_diversity_for_standard_intent`

- `Synthesize` 侧：section 级证据分配与去重
  - 目标：
    - section 选证不再机械补满，而是优先保留跨 section 的唯一主证据
    - 标准解读 3 节能稳定分配为：
      - `policy.standard`
      - `policy.guide`
      - `policy.notice`
  - 关键测试：
    - `tests/test_synthesize_agent.py::test_synthesize_agent_dedupes_duplicate_evidence_and_prefers_intent_matched_subtype`

- `Writer` 侧：正文 section 只优先使用本节主证据
  - 目标：
    - 规则版 Writer 每节正文默认只写 `selected_evidence[0]`
    - LLM prompt 明确要求“优先只用本节第一条证据，禁止跨 section 借证据”
  - 关键测试：
    - `tests/test_writer_agent.py::test_writer_agent_prefers_first_section_evidence_in_rules_mode`
    - `tests/test_writer_agent.py::test_writer_agent_llm_prompt_requires_section_local_evidence`

- `Reviewer` 侧：section 证据一致性检查
  - 目标：
    - 能抓到“正文遗漏本节主证据”
    - 能抓到“正文越界引用了别的 section 的证据”
    - 正常工作流不应被 mock 数据里的同质 summary 误伤
  - 关键测试：
    - `tests/test_reviewer_agent.py::test_reviewer_agent_flags_missing_primary_section_evidence`
    - `tests/test_reviewer_agent.py::test_reviewer_agent_flags_cross_section_evidence_leakage`

当前这一整条策略链的推荐回归命令是：

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 -m pytest tests/test_researcher_agent.py tests/test_real_retrieval.py tests/test_planner_agent.py tests/test_synthesize_agent.py tests/test_writer_agent.py tests/test_reviewer_agent.py
```

最近一次这组回归结果为：

```text
33 passed, 3 warnings
```

---

## 10. 真实样例验证

当前建议固定保留一条“真实样例验证”基线，用来快速确认：

- `Researcher` 是否补齐了标准解读需要的 3 篇核心证据
- `Synthesize` 是否把 3 篇证据稳定分配到 3 个 section
- `Writer` 是否每节只优先使用本节主证据
- `Reviewer` 是否把 section 证据一致性记为强项而不是误判为问题

### 10.1 固定样例

- 任务主题：
  - `热泵安装、维修、存储和运输技术要求标准解读`
- 目标受众：
  - `热泵行业从业者`
- 任务目标：
  - `输出一篇标准解读文章`
- 关键词：
  - `热泵 标准 技术要求`

### 10.2 样例输入命令

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/main.py --topic '热泵安装、维修、存储和运输技术要求标准解读' --audience '热泵行业从业者' --goal '输出一篇标准解读文章' --keywords 热泵 标准 技术要求 --require-internal --use-real-tools
```

### 10.3 最新样例导出文件

当前固定参考最新样例：

- `data/exports/20260421-220925-热泵安装-维修-存储和运输技术要求标准解读.json`

如果后续又重新跑出更新版本，应优先核对：

- section 的 `selected_evidence`
- `internal_context`
- `review_report`

### 10.4 预期 section -> evidence 映射

当前这条样例的稳定预期是：

- `标准背景与适用范围`
  - 主证据：`标准《使用可燃性制冷剂热泵安装、维修、存储和运输技术要求》正式启动编制`
  - URL：`https://www.chpa.org.cn/news/detail/8789.html`
  - subtype：`policy.standard`
- `关键要求与实施影响`
  - 主证据：`国家能源局：鼓励用热（冷）需求旺盛的产业园区，通过热泵供热（制冷）等方式，打造以新能源为主体的多能耦合综合供能站。`
  - URL：`https://www.chpa.org.cn/news/detail/8811.html`
  - subtype：`policy.guide`
- `落地建议与后续关注点`
  - 主证据：`鼓励应用高效热泵！五部委联合发布《关于开展零碳工厂建设工作的指导意见》的通知`
  - URL：`https://www.chpa.org.cn/news/detail/8899.html`
  - subtype：`policy.notice`

### 10.5 样例通过标准

这条真实样例当前应至少满足：

- `internal_context` 中有 3 个唯一 URL
- 3 个核心 subtype 为：
  - `policy.standard`
  - `policy.guide`
  - `policy.notice`
- `writer_material_pack.sections` 中 3 个 section 各只分配 1 条主证据
- 正文 section 不再重复混用别节主证据
- `review_report.strengths` 中包含：
  - `章节正文与已分配证据基本保持一致。`

### 10.6 快速核对命令

查看最新样例导出：

```bash
ls -1t /data/zyq/qianliyan/data/exports/*热泵安装-维修-存储和运输技术要求标准解读.json | head -n 1
```

查看 section -> evidence 映射：

```bash
sed -n '80,190p' /data/zyq/qianliyan/data/exports/20260421-220925-热泵安装-维修-存储和运输技术要求标准解读.json
```

查看 review 结果：

```bash
rg -n 'review_report|章节正文与已分配证据基本保持一致|issues|revision_actions' /data/zyq/qianliyan/data/exports/20260421-220925-热泵安装-维修-存储和运输技术要求标准解读.json
```

---

## 11. 已踩过的重要坑

### 11.1 VS Code 误指向 `.venv`

以前出现过：

```text
spawn /data/zyq/qianliyan/.venv/bin/python ENOENT
```

当前应统一使用：

```bash
/data/zyq/qianliyan/qianliyan/bin/python3.11
```

### 11.2 仓库内临时 Python 脚本要加 `PYTHONPATH`

如果用 heredoc 跑一次性 Python 脚本，建议这样：

```bash
PYTHONPATH=/data/zyq/qianliyan /data/zyq/qianliyan/qianliyan/bin/python3.11 - <<'PY'
...
PY
```

否则可能报：

```text
ModuleNotFoundError: No module named 'scripts.ingest_kb'
```

### 11.3 ingest 时必须先扩链再过滤页面

如果先过滤首页/栏目页，再决定要不要抽链接，可能导致：

```text
Ingested 0 pages
```

### 11.4 Tavily key 缺失时不要把系统做死

当前策略是：

- 有 key 就走真实 Tavily
- 没 key 或 key 无效就降级到 mock external tool

### 11.5 回填 KB 字段后要主动重建索引

如果只是给 `data/kb_processed/*.json` 补了 `doc_subtype` 等字段，但没有重建 `data/vector_store`：

- 工作流虽然还能跑
- 但向量检索元数据不会自动带上这些新字段
- 最终 evidence 结构可能看不出二级类型增强

因此这类字段回填后，建议立刻重新执行一次：

```bash
HF_HOME=/data/zyq/qianliyan/data/model_cache /data/zyq/qianliyan/qianliyan/bin/python3.11 scripts/build_kb_index.py --chunk-size 500 --chunk-overlap 100 --embedding-backend semantic --embedding-model BAAI/bge-small-zh-v1.5 --embedding-device cpu
```

---

## 11. 当前最值得继续推进的下一步

优先级最高的建议方向：

### 方向 A：继续细化内部 KB 分类

当前二级分类已经接通一批。下一步可以继续补更细的 subtype，例如：

- `policy.interpretation`
- `policy.case`
- `event.training`
- `event.award`
- `member.directory`
- `about.contact`

这样 `ResearcherAgent` 的检索策略会更精细。

### 方向 B：继续提升 ingest 质量与回填质量

可继续针对少量残留页面增强：

- “主持人/嘉宾列表”块识别
- “论坛议程列表”块识别
- “页尾推荐/相关阅读”块识别
- 标题层级识别
- 时间字段更强抽取
- 已有 KB 文档批量回填 `doc_subtype`

### 方向 C：继续增强 Researcher 策略

目前已做：

- query rewrite
- rerank
- snippet clipping
- doc_type preference

下一步可以做：

- 任务意图 -> 查询模板映射
- 多 query 分工
- 更显式的重排特征
- 按 `published_at` 做更强时效性控制

### 方向 D：扩展 Spark 驱动节点

当前 Spark 主要优先替换：

- `PlannerAgent`
- `WriterAgent`

后续还可以考虑：

- `ReviewerAgent`
- 更智能的 router validation

---

## 12. 如果下一次新开对话，建议这样接力

你可以把这份文档直接贴给新的对话，并补一句类似：

```text
请先阅读 /data/zyq/qianliyan/PROJECT_CONTEXT.md，然后继续从“最值得继续推进的下一步”里的方向 A 或 B 开始开发。
```

如果要更具体一点，可以直接说：

- 继续把 doc_type 拆成二级分类并接入 ResearcherAgent
- 继续增强 ingest，处理主持人/论坛列表/页尾推荐等块级噪音
- 继续增强 internal RAG 的 query rewrite / rerank / citation clipping
- 继续把 PlannerAgent / WriterAgent 的规则版替换成 Spark 驱动

---

## 13. 当前文档的用途

这份文档不是产品文档，而是“开发接力文档”。

它的目标是让下一次新对话的模型能快速知道：

- 这个项目想做什么
- 目前做到哪一步了
- 关键架构约束是什么
- 真实环境该怎么跑
- 哪些坑已经踩过
- 下一步最自然应该往哪条主线继续
