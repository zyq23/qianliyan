# Real LLM Acceptance Report

generated_at: 2026-05-06T16:53:31

## Summary

- 热泵行业政策动态: planner=spark, writer=spark, reviewer=spark, used_llm=True, score=95, passed=True
- 低温除湿干化技术在中药材加工中的应用: planner=spark, writer=spark, reviewer=rules, used_llm=True, score=100, passed=False
- 热泵安装、维修、存储和运输技术要求标准解读: planner=spark, writer=spark, reviewer=spark, used_llm=True, score=92, passed=True

## 热泵行业政策动态

- audience: 市场推广负责人
- goal: 生成一篇公众号趋势解读稿
- runtime: planner=spark; writer=spark; reviewer=spark; internal=faiss; external=source_registry_collect_dedupe_extract; used_llm=True; used_real_tools=True
- review: passed=True; score=95
- workflow status: finalized
- planned title: 热泵行业政策动态：关键信号、现实影响与应对建议
- retrieval queries: 热泵行业政策动态 | 热泵行业政策动态 政策 文件 解读 | 热泵行业政策动态 通知 指南 标准 | 热泵行业政策动态 行业 影响 应对
- source coverage count: 5
- review strengths: 文章包含明确标题。；文章结构较完整，包含多个分节。；文章包含结语收束。；文章保留了参考线索，具备基础可追溯性。
- revision actions: 进行更深入的校对和编辑，修正拼写错误和不完整句子，确保文章质量
- export json: data/exports/20260506-165455-热泵行业政策动态.json
- export markdown: data/exports/20260506-165455-热泵行业政策动态.md
- export cover: data/exports/20260506-165455-热泵行业政策动态.cover.svg

### Draft Excerpt

```markdown
# 热泵行业政策动态：关键信号、现实影响与应对建议

围绕“热泵行业政策动态”，本文面向市场推广负责人展开分析，围绕政策文件的关键信号、核心要求与落地建议组织内容，帮助读者把握关键信息并形成可执行判断。

## 行业背景与现实问题
【关于印发《推动热泵行业高质量发展行动方案》的通知(发改环资〔2025〕313号)】-国家发展和改革委员会属于公开政策解读材料，至少可以用来确认本节讨论的政策方向与执行关注点。

对市场推广负责人来说，更重要的不是先放大地方补贴或地区差异，而是先把政策关注点翻译成客户真正关心的应用场景、项目边界和节能改造价值。

## 企业方案如何响应这些变化
【国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》】-国家发展和改革委员会属于公开政策解读材料，至少可以用来确认本节讨论的政策方向与执行关注点。

更稳妥的动作是把对外叙事收拢到可核验能力，例如适用场景、交付经验、运维保障和已有案例，避免在配套细则尚未充分展开时提前承诺具体红利。

## 落地价值与下一步建议
【加快热泵技术推广应用 培育热泵绿色低碳产业——《推动热泵行业高质量发展行动方案》解读之三】-国家发展和改革委员会属于公开政策解读材料，至少可以用来确认本节讨论的政策方向与执行关注点。

下一步更值得跟踪的是正式通知、解读口径和地方执行安排是否继续细化；市场推广端可以同步更新宣传材料、客户问答与项目筛选标准，先把可核验信息沉淀成统一口径。

## 结语
围绕热泵行业政策动态，更稳妥的下一步是持续跟踪正式文件、适用条款和一线应用反馈，再据此更新内部判断与后续动作。

## 参考线索
- 【关于印发《推动热泵行业高质量发展行动方案》的通知(发改环资〔2025〕313号)】-国家发展和改革委员会 -> https://www.ndrc.gov.cn/xxgk/zcfb/tz/202504/t20250402_1396954.html
- 【国家发展改革委等部门发布《推动热泵行业高质量发展行动方案》】-国家发展和改革委员会 -> https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250402_1396973.html
- 【加快热泵技术推广应用 培育热泵绿色低碳产业——《推动热泵行业高质量发展行动方案》解读之三】-国家发展和改革委员会 -> https://www.ndrc.gov.cn/xxgk/jd/jd/202504/t20250408_1397092.html

<!-- audience: 市场推广负责人; tone: professional; goal: 生成一篇公众号趋势解读稿 -->
```

## 低温除湿干化技术在中药材加工中的应用

- audience: 中药材加工企业负责人
- goal: 生成一篇公众号技术解读稿
- runtime: planner=spark; writer=spark; reviewer=rules; internal=faiss; external=source_registry_collect_dedupe_extract; used_llm=True; used_real_tools=True
- review: passed=False; score=100
- workflow status: finalized
- planned title: 低温除湿干化技术在中药材加工中的应用：技术原理、应用边界与实施建议
- retrieval queries: 低温除湿干化技术在中药材加工中的应用 | 低温除湿干化技术在中药材加工中的应用 工艺 参数 质量 | 低温除湿干化技术在中药材加工中的应用 温湿度 能耗 案例 | 低温除湿干化技术在中药材加工中的应用 检测 实测 应用
- source coverage count: 5
- review strengths: 文章包含明确标题。；文章结构较完整，包含多个分节。；文章包含结语收束。；文章保留了参考线索，具备基础可追溯性。
- acceptance failures: Reviewer did not run in spark mode.；Reviewer Spark call failed and fell back to rules mode: Reviewer payload is missing required passed/score fields.
- runtime warnings: Reviewer Spark call failed and fell back to rules mode: Reviewer payload is missing required passed/score fields.
- export json: data/exports/20260506-165614-低温除湿干化技术在中药材加工中的应用.json
- export markdown: data/exports/20260506-165614-低温除湿干化技术在中药材加工中的应用.md
- export cover: data/exports/20260506-165614-低温除湿干化技术在中药材加工中的应用.cover.svg

### Draft Excerpt

```markdown
# 低温除湿干化技术在中药材加工中的应用：技术原理、应用边界与实施建议

围绕“低温除湿干化技术在中药材加工中的应用”，本文面向中药材加工企业负责人展开分析，围绕技术原理、参数边界与落地应用组织内容，帮助读者把握关键信息并形成可执行判断。

## 工艺场景与现实问题
围绕传统工艺的现实痛点、为什么需要更可控的技术路径，现有公开线索还不足以支撑具体工艺细节或定量结论。此处宜先交代工艺边界、观测重点与验证方法，待补齐实测数据或工艺资料后，再形成更细化的技术判断。

## 技术原理与参数边界
《六神曲发酵工艺和设备专利导航报告》显示，因而发酵设备除了控制温 度、湿度之外，还需要有发酵过程的探测器，监测发酵终点

低温除湿干化技术是一种新兴的中药材加工技术，它通过控制温湿度、能耗和质量指标，实现了中药材的高效干燥。该技术的核心在于其独特的工艺机理和可核验的参数边界。

### 核心工艺与关键模块

低温除湿干化技术主要包括预处理、低温除湿、高温干燥和后处理四个关键步骤。这些步骤共同作用，确保了中药材在干燥过程中的品质和安全性。

### 温湿度、能耗、质量指标的可核验边界

在实际应用中，低温除湿干化技术的温湿度、能耗和质量指标都有明确的可核验边界。例如，在温湿度控制方面，可以通过实时监测和调整来确保中药材的干燥效果；在能耗方面，可以通过优化设备结构和运行参数来降低能耗；在质量指标方面，可以通过严格的质量控制和检测来保证中药材的品质。

## 质量控制与实施建议
围绕质量控制与验证方法、实施路径与下一步建议，现有公开线索还不足以支撑具体工艺细节或定量结论。此处宜先交代工艺边界、观测重点与验证方法，待补齐实测数据或工艺资料后，再形成更细化的技术判断。

## 结语
围绕低温除湿干化技术在中药材加工中的应用，更稳妥的下一步是持续跟踪正式文件、适用条款和一线应用反馈，再据此更新内部判断与后续动作。

## 参考线索
- [PDF] 六神曲发酵工艺和设备专利导航报告 -> https://www.nxgy.gov.cn/zwgk/zcwj/qtwj/bmwi/202310/P020231013607897454460.pdf

<!-- audience: 中药材加工企业负责人; tone: professional; goal: 生成一篇公众号技术解读稿 -->
```

## 热泵安装、维修、存储和运输技术要求标准解读

- audience: 热泵行业从业者
- goal: 生成一篇公众号标准解读稿
- runtime: planner=spark; writer=spark; reviewer=spark; internal=faiss; external=source_registry_collect_dedupe_extract; used_llm=True; used_real_tools=True
- review: passed=True; score=92
- workflow status: finalized
- planned title: 热泵安装、维修、存储和运输技术要求标准解读：关键要求、适用范围与落地建议
- retrieval queries: 热泵安装、维修、存储和运输技术要求标准解读 | 热泵安装、维修、存储和运输技术要求标准解读 现行标准 规程 适用范围 | 热泵安装、维修、存储和运输技术要求标准解读 安装 维修 存储 运输 规程 | 热泵安装、维修、存储和运输技术要求标准解读 应用技术规程 施工验收
- source coverage count: 5
- review strengths: 文章包含明确标题。；文章结构较完整，包含多个分节。；文章包含结语收束。；文章保留了参考线索，具备基础可追溯性。
- review issues: 证据使用较为克制，但缺少具体案例或数据支持；整体适合企业市场推广场景，但需要补充更多实际案例或数据以增强说服力
- revision actions: 补充更多实际案例或数据以增强说服力；考虑引入更多行业专家的观点或分析，以增加内容的权威性和深度
- export json: data/exports/20260506-165720-热泵安装-维修-存储和运输技术要求标准解读.json
- export markdown: data/exports/20260506-165720-热泵安装-维修-存储和运输技术要求标准解读.md
- export cover: data/exports/20260506-165720-热泵安装-维修-存储和运输技术要求标准解读.cover.svg

### Draft Excerpt

```markdown
# 热泵安装、维修、存储和运输技术要求标准解读：关键要求、适用范围与落地建议

围绕“热泵安装、维修、存储和运输技术要求标准解读”，本文面向热泵行业从业者展开分析，围绕政策文件的关键信号、核心要求与落地建议组织内容，帮助读者把握关键信息并形成可执行判断。

## 标准背景与适用范围
围绕标准启动或发布背景、适用对象与业务场景，现有公开线索还不足以支撑现行条款层面的细化解读。此处宜先明确适用边界与风险点，待补齐正式发布且已生效的规范原文后，再补充具体条款、操作要求和责任界面。

## 关键要求与实施影响
围绕需要重点关注的技术要求、对安装、维修、存储、运输环节的影响，现阶段能够直接核验的公开证据仍然有限。此处宜先说明已知事实、适用边界和后续关注点，避免写成未经核验的确定性结论。

## 落地建议与后续关注点
围绕企业内部可优先开展的准备动作、后续标准编制与实施进度，现阶段能够直接核验的公开证据仍然有限。此处宜先说明已知事实、适用边界和后续关注点，避免写成未经核验的确定性结论。

## 结语
热泵安装、维修、存储和运输技术要求标准是行业发展的重要支撑。通过深入解读该标准，热泵行业从业者可以更好地理解标准的核心要求，明确业务目标，从而在实际工作中更加得心应手。期待更多同行加入我们的讨论，共同推动热泵行业的健康发展。

## 参考线索
- 暂无可用参考线索。

<!-- audience: 热泵行业从业者; tone: professional; goal: 生成一篇公众号标准解读稿 -->
```
