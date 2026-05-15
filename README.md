# qianliyan-multi-agent

一个面向比赛答辩的 Python 多智能体内容生产系统，主链覆盖：

- 对话能力路由
- 发布计划创建 / 查看 / 执行
- 外部真实来源采集与 coverage 统计
- 内部知识增强检索
- 规划 / 研究 / 综合 / 写作 / 评审 / 导出
- Web 工作台与结果展示页

## 快速启动

后端：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/web_main.py --host 0.0.0.0 --port 8000
```

前端：

```bash
cd /data/zyq/qianliyan/frontend
npm run dev -- --host 0.0.0.0 --port 5173
```

## 基础验证

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 -m pytest -q
```

烟雾演示验证：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/demo_smoke_main.py
```

## 强样例验收

固定的三类强样例验收入口：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/strong_sample_acceptance_main.py
```

真实模式验收：

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/strong_sample_acceptance_main.py --use-spark --use-real-tools
```

该命令会输出：

- route 决策
- 检索摘要
- section -> evidence 映射
- reviewer 结果
- 导出路径
- `data/acceptance/acceptance_index.html`

## 真实来源 coverage 演示

```bash
cd /data/zyq/qianliyan
/data/zyq/qianliyan/qianliyan/bin/python3.11 app/external_coverage_main.py \
  --topic "热泵行业政策动态" \
  --keywords 热泵 政策 节能 低碳 \
  --use-real-tools
```

## 演示脚本

固定答辩路径与回退口径见：

- [DEMO_RUNBOOK.md](/data/zyq/qianliyan/DEMO_RUNBOOK.md)
- [COMPETITION_ARCHITECTURE.md](/data/zyq/qianliyan/COMPETITION_ARCHITECTURE.md)
