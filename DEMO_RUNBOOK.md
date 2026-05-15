# 答辩演示脚本与验收清单

最后更新：2026-05-11

## 1. 目标

这份文档只服务于两件事：

- 固化答辩时的固定操作脚本
- 固化每条演示链的验收口径与回退方案

建议答辩时优先走 Web 工作台主链，不要现场临时切换到底层 CLI，除非需要证明某一条能力已经独立落地。

---

## 2. 演示前准备

### 2.1 Python 后端

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/web_main.py --host 0.0.0.0 --port 8000
```

### 2.2 React 前端

```bash
cd /data/zyq/qianliyan/frontend
npm run dev -- --host 0.0.0.0 --port 5173
```

### 2.3 基础回归

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 -m pytest tests/test_web_app.py -q
cd /data/zyq/qianliyan/frontend
npm run build
```

### 2.4 答辩前烟雾验证

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/demo_smoke_main.py
```

通过口径：

- 输出 `demo_smoke=PASS`
- `workflow_chain_ok=True`
- `plan_create_ok=True`
- `plan_execute_ok=True`
- `ask_chain_ok=True`

如果要验证真实模式可用性，单独执行：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/demo_smoke_main.py --use-spark --use-real-tools
```

真实模式验收口径：

- 若真实外部采集可用，应看到 `demo_smoke=PASS` 且 `workflow_result_ready=True`
- 若真实外部采集不可用，允许看到 `demo_smoke=FAIL`
- 此时必须同时确认：
  - `workflow_result_ready=False`
  - `workflow_honest_real_failure=True`
- 这表示系统没有把 `mock_external` 伪装成真实结果

通过口径：

- `tests/test_web_app.py` 全通过
- `frontend` build 通过
- Web 工作台可打开

### 2.5 强样例验收基线

建议答辩前固定再跑一轮三类强样例验收：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/strong_sample_acceptance_main.py
```

若要验证真实模式：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/strong_sample_acceptance_main.py --use-spark --use-real-tools
```

通过口径：

- 每条样例都输出 `route_decision`
- 每条样例都输出 `section -> evidence` 映射
- 每条样例都输出 `review_report`
- 成功样例必须带 `export_paths`
- 生成 `data/acceptance/acceptance_index.html`

补充说明：

- 当前真实知识源的稳定正文落库主链，仍以 `gdjikang.com` 与 `chpa.org.cn` 为主。
- `gdepi.com` 已完成来源注册与探针验证，但其动态模块链存在 EdgeOne `567` 拦截，暂不作为“已稳定正文采集源”现场承诺。
- 对于当前 KB 与外部保留证据均缺少直达语料的主题，系统现在会显式返回“未生成可交付文章 / 证据不足”。
- 因此答辩时不要把“中药材加工”类题目当作主演示案例，除非现场目标就是展示系统的诚实降级能力。

---

## 3. 主演示链 A：对话路由 -> 内容生成 -> 结果页

### 3.1 输入

在工作台输入：

```text
帮我生成一篇热泵政策解读公众号文章
```

推荐主演示题只从已验收样例中选：

- 政策类：`帮我生成一篇热泵政策解读公众号文章`
- 技术类：`低温除湿干化技术在食品加工中的应用`
- 企业类：`吉康环境公司介绍`

### 3.2 现场展示点

按这个顺序讲：

1. 顶部 `Demo Status`
- `Session` 已建立
- `Capability` 命中内容生成能力
- `Result` 初始为“未产出”

2. 右侧 `阶段总览`
- `能力路由` 显示命中的 capability
- `执行阶段` 从等待 -> 工作流执行 -> 完成

3. 右侧 `执行时间线`
- 出现 `route_decision`
- 出现 `workflow_started`
- 出现 `workflow_completed`
- 出现 `result_ready`

4. 右侧 `结果中心`
- 出现主结果卡
- 展示 `mode_badge / score / coverage`

5. 自动跳转或手动跳转到结果页
- 展示标题
- 展示正文
- 展示封面 SVG
- 展示证据摘要
- 展示导出入口

### 3.3 验收口径

必须满足：

- 工作台中能看到 capability route
- 本轮最终出现 `result_ready`
- 结果页能加载 `GeneratedArticlePackage`
- 结果页能看到标题、正文、分数、coverage、导出链接

若当前环境真实外部采集不可用：

- 这条链不应作为现场主演示链
- 允许展示 `workflow_completed = failed`
- 必须明确说明失败原因是外部真实采集不可用，而不是系统静默回退生成伪真内容

---

## 4. 主演示链 B：对话建计划 -> 查看计划 -> 执行计划 -> 看结果

### 4.1 输入

在工作台输入：

```text
下周一 09:00 发一篇热泵政策解读公众号文章
```

### 4.2 现场展示点

按这个顺序讲：

1. 顶部 `Demo Status`
- `Capability` 命中计划能力
- `Plan` 变成已有 active plan

2. 右侧 `阶段总览`
- `计划状态` 变成已有计划

3. 右侧 `发布计划`
- 展示计划名称
- 展示任务计数
- 展示任务预览

4. 点击计划卡片
- 展开计划详情
- 展示 `planned / triggered / completed / failed / remaining`

5. 点击 `执行当前计划`
- 显示执行反馈
- 最近运行区出现结果
- 点击 `查看结果`

### 4.3 验收口径

必须满足：

- 能创建计划
- 能看到任务拆分结果
- 能执行计划
- 执行后有最近运行结果
- 能从计划区跳到结果页

---

## 5. 主演示链 C：标准问答 / 直连工具路由

### 5.1 输入

在工作台输入：

```text
热泵安装、维修、存储和运输技术要求标准的核心要求是什么？
```

### 5.2 现场展示点

按这个顺序讲：

1. 顶部 `Demo Status`
- `Capability` 命中问答能力

2. 右侧 `阶段总览`
- `能力路由` 命中 direct tool 路径
- `执行阶段` 显示检索开始/结束

3. 右侧 `执行时间线`
- 出现 `direct_tool_started`
- 出现 `direct_tool_completed`

4. 左侧对话区
- 输出回答正文
- 不是空回复

### 5.3 验收口径

必须满足：

- 命中 direct tool 路径
- 能看到检索阶段
- 返回非空回答

说明：

- 这条链主要证明“对话式能力壳真的会调能力”
- 不作为最终文章质量主证明链

---

## 6. 辅助 CLI 演示入口

### 6.1 外部来源 coverage 专项演示

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/external_coverage_main.py \
  --topic "热泵行业政策动态" \
  --keywords 热泵 政策 节能 低碳 \
  --use-real-tools
```

用途：

- 证明 6 站来源覆盖链已经独立落地
- 展示 coverage table 和 hit details

### 6.2 计划持久化 / tick 演示

列计划：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/publish_plan_main.py --list-plans
```

跑一个 tick：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/publish_plan_main.py --tick
```

### 6.3 导出展示页索引

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/package_demo_main.py --render-index
```

若已有验收 JSON：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/package_demo_main.py \
  --render-acceptance-index \
  --acceptance-json data/acceptance/<your-file>.json
```

### 6.4 答辩素材包

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/presentation_pack_main.py
```

用途：

- 汇总最新 `display_html / exports index / plan index / acceptance index`
- 输出建议截图清单
- 固化推荐演示顺序

---

## 7. 正式验收清单

### 7.1 Web 工作台

- 页面能打开
- 顶部 `Demo Status` 可见
- 右侧存在 `阶段总览 / 结果中心 / 发布计划`

### 7.2 对话主链

- 能看到 capability route
- 能看到执行阶段变化
- 能看到结果或计划更新

### 7.3 结果页

- 能展示 `GeneratedArticlePackage`
- 能看正文、分数、coverage、导出入口

### 7.4 计划链

- 能创建计划
- 能查看计划状态
- 能执行计划
- 能看到最近执行结果

### 7.5 真实能力说明

答辩表述应明确：

- 当前系统支持 `Spark / Real Tools` 开关
- 工作台已显式展示当前运行模式
- mock/rules 仅用于开发或降级兜底

---

## 8. 现场回退方案

### 8.1 若 Web 前端异常

回退到：

- `app/publish_plan_main.py`
- `app/external_coverage_main.py`
- `app/package_demo_main.py`

原则：

- 先证明能力存在
- 再说明 Web 壳只是统一展示层

### 8.2 若真实外部采集不稳定

优先展示：

- 已导出的 package 结果页
- 已生成的 acceptance / exports / coverage 报告

不要在答辩现场临时调检索策略。

### 8.3 若 Spark 凭证或实时生成异常

不要硬跑全链。

改为展示：

- 已导出的 `GeneratedArticlePackage`
- `data/acceptance/` 中已有真实验收记录
- 工作台的计划与结果恢复能力

---

## 9. 推荐答辩顺序

建议固定为：

1. 先开工作台，讲顶部状态条和能力壳
2. 演示“对话生成文章”
3. 演示“建计划并执行”
4. 演示结果页
5. 如需证明底层能力，再补 coverage CLI 或 plan tick CLI

不要一上来就先讲底层实现细节。
