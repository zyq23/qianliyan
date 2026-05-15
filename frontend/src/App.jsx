import { Link, Route, Routes, useLocation, useNavigate, useParams } from "react-router-dom";
import ReactMarkdown from "react-markdown";
import { useEffect, useMemo, useState } from "react";
import {
  createPlanFromConversation,
  executePlan,
  fetchPlanDetail,
  fetchPlans,
  fetchResultDetail,
  fetchResults,
  streamConversation,
} from "./api";

function App() {
  return (
    <Routes>
      <Route path="/" element={<WorkbenchPage />} />
      <Route path="/results/:resultId" element={<ResultPage />} />
    </Routes>
  );
}

function WorkbenchPage() {
  const navigate = useNavigate();
  const [message, setMessage] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [messages, setMessages] = useState([]);
  const [routeDecision, setRouteDecision] = useState(null);
  const [notes, setNotes] = useState([]);
  const [sessionSummary, setSessionSummary] = useState(null);
  const [results, setResults] = useState([]);
  const [plans, setPlans] = useState([]);
  const [selectedPlan, setSelectedPlan] = useState(null);
  const [loading, setLoading] = useState(false);
  const [useSpark, setUseSpark] = useState(true);
  const [useRealTools, setUseRealTools] = useState(true);
  const [statusLine, setStatusLine] = useState("等待输入");
  const [timeline, setTimeline] = useState([]);
  const [streamError, setStreamError] = useState("");
  const [planActionNote, setPlanActionNote] = useState("");
  const [runtimeRisk, setRuntimeRisk] = useState(null);

  const latestTimeline = timeline[timeline.length - 1] || null;
  const activePlanDetail = selectedPlan;
  const activePlanStatus = activePlanDetail?.status_summary || null;
  const activePlanTasks = activePlanDetail?.tasks || [];
  const activePlanHistory = activePlanDetail?.run_history || [];
  const latestPlanRun = activePlanHistory[0] || null;
  const latestResultCard =
    results.find((item) => item.result_id === sessionSummary?.latest_result_id) || results[0] || null;
  const runtimeBadge = useMemo(() => {
    if (useSpark && useRealTools) return "真实模式";
    if (useSpark || useRealTools) return "部分降级";
    return "规则兜底";
  }, [useRealTools, useSpark]);
  const latestResultNeedsAttention = useMemo(() => {
    if (!latestResultCard) return false;
    const runtime = latestResultCard.runtime_summary || {};
    const coverage = latestResultCard.source_coverage_count || 0;
    return (
      coverage <= 0 ||
      ["none", "mock_external"].includes(runtime.external_retrieval_mode) ||
      Boolean(latestResultCard.has_warnings)
    );
  }, [latestResultCard]);
  const latestWarningReasons = latestResultCard?.warning_reasons || [];
  const activeRiskSummary = runtimeRisk || sessionSummary?.runtime_risk_summary || null;
  const activeRiskReasons = activeRiskSummary?.warning_reasons || [];

  const modeSummaryLines = [
    useSpark ? "Planner / Writer / Reviewer 优先走 Spark LLM" : "当前生成链走规则兜底",
    useRealTools ? "外部采集与 coverage 走真实工具链" : "外部采集当前走 mock 工具链",
  ];

  const latestCoverageHighlight = latestResultCard?.source_coverage_count
    ? `最近结果覆盖 ${latestResultCard.source_coverage_count} 个来源`
    : "当前还没有可展示的来源覆盖结果";

  const stageCards = useMemo(() => {
    const routeReady = Boolean(routeDecision);
    const hasPlan = Boolean(selectedPlan || sessionSummary?.has_active_publish_plan);
    const hasResult = Boolean(sessionSummary?.has_workflow_result || latestResultCard);

    let executionStatus = "等待触发";
    let executionDetail = "发送自然语言后开始路由、采集和工作流执行。";
    if (streamError) {
      executionStatus = "异常";
      executionDetail = streamError;
    } else if (latestTimeline?.kind === "workflow" || latestTimeline?.kind === "tool") {
      executionStatus = "执行中";
      executionDetail = latestTimeline.text;
    } else if (timeline.some((item) => item.kind === "workflow" || item.kind === "tool")) {
      executionStatus = "已完成";
      executionDetail = latestTimeline?.text || "本轮执行已经结束。";
    }

    return [
      {
        key: "plan",
        title: "1. 计划与拆任务",
        status: hasPlan ? "已建立" : "待建立",
        detail: selectedPlan
          ? `${selectedPlan.plan.name} · ${selectedPlan.status_summary.task_count} 个任务`
          : "支持自然语言创建发布计划，并在同一会话里查看和执行。",
      },
      {
        key: "collect",
        title: "2. 外部采集与处理",
        status: useRealTools ? "真实采集中" : "开发兜底",
        detail: useRealTools
          ? "采集政策、技术、行业动态，并输出 coverage 与来源说明。"
          : "当前为 mock 工具链，仅用于演示流程，不代表真实外部证据质量。",
      },
      {
        key: "generate",
        title: "3. RAG 内容生成",
        status: routeReady ? "已命中" : "待路由",
        detail: routeReady
          ? `${routeDecision.capability_name} · ${routeDecision.execution_mode}`
          : "对话会先命中 capability，再决定直连工具还是进入内容工作流。",
      },
      {
        key: "review",
        title: "4. 评审与交付",
        status: hasResult ? "已产出" : executionStatus,
        detail: hasResult
          ? `${latestResultCard?.title || sessionSummary?.latest_result_title || "已生成 package"}`
          : executionDetail,
      },
    ];
  }, [latestResultCard, latestTimeline, routeDecision, selectedPlan, sessionSummary, streamError, timeline, useRealTools]);

  const demoStatusItems = [
    {
      label: "运行模式",
      value: runtimeBadge,
      detail: `${useSpark ? "Spark" : "Rules"} / ${useRealTools ? "Real Tools" : "Mock Tools"}`,
    },
    {
      label: "当前能力",
      value: routeDecision?.capability_name || sessionSummary?.active_capability || "待路由",
      detail: routeDecision?.execution_mode || "等待本轮决策",
    },
    {
      label: "活跃计划",
      value: activePlanDetail?.plan?.name || (sessionSummary?.has_active_publish_plan ? "会话中已有计划" : "暂无"),
      detail: activePlanStatus
        ? `remaining ${activePlanStatus.remaining_tasks} / total ${activePlanStatus.task_count}`
        : "当前没有计划状态摘要",
    },
    {
      label: "最新结果",
      value: latestResultCard?.title || sessionSummary?.latest_result_title || "未产出",
      detail: latestResultCard
        ? `${latestResultNeedsAttention ? "需人工核验" : latestResultCard.mode_badge} · score ${latestResultCard.score}`
        : latestCoverageHighlight,
    },
  ];

  const capabilityExamples = [
    "帮我生成一篇吉康环境技术创新介绍文章",
    "帮我生成一篇污泥低温干化设备优势解读文章",
    "帮我生成一篇吉康环境客户案例介绍文章",
    "下周一 09:00 发一篇低温干化技术方案公众号文章",
    "查看刚才的发布计划",
    "执行刚才的发布计划",
    "当前计划状态怎样",
    "热泵安装、维修、存储和运输技术要求标准的核心要求是什么？",
  ];

  function pushTimeline(kind, text) {
    setTimeline((prev) => [
      ...prev.slice(-11),
      {
        kind,
        text,
        at: new Date().toLocaleTimeString("zh-CN", { hour12: false }),
      },
    ]);
  }

  async function loadResources() {
    const [resultPayload, planPayload] = await Promise.all([fetchResults(), fetchPlans()]);
    setResults(resultPayload.items || []);
    setPlans(planPayload.items || []);
  }

  useEffect(() => {
    loadResources().catch(() => {});
  }, []);

  async function handleSend(event) {
    event.preventDefault();
    if (!message.trim() || loading) return;
    const userMessage = message.trim();
    setLoading(true);
    setStatusLine("正在进行能力路由");
    setNotes([]);
    setStreamError("");
    setPlanActionNote("");
    setTimeline([]);
    setRuntimeRisk(null);
    setMessages((prev) => [...prev, { role: "user", content: userMessage }]);
    setMessage("");

    try {
      await streamConversation(
        {
          message: userMessage,
          session_id: sessionId,
          use_spark: useSpark,
          use_real_tools: useRealTools,
        },
        {
          onEvent(eventName, data) {
            if (eventName === "session_started") {
              pushTimeline("system", data.has_existing_session ? "继续已有会话" : "已启动新会话");
              setStatusLine(data.has_existing_session ? "继续当前会话" : "已建立新会话");
            } else if (eventName === "route_decision") {
              setRouteDecision(data.route_decision);
              setStatusLine("能力已命中");
              pushTimeline(
                "route",
                `${data.route_decision?.capability_name || "unknown"} · ${data.route_decision?.execution_mode || ""}`
              );
            } else if (eventName === "message_note") {
              setNotes((prev) => [...prev, data.message]);
              pushTimeline("note", data.message);
            } else if (eventName === "direct_tool_started") {
              setStatusLine(`正在执行检索：${data.tool_name || data.capability}`);
              pushTimeline("tool", `开始检索：${data.tool_name || data.capability}`);
            } else if (eventName === "direct_tool_completed") {
              setStatusLine(`检索完成，证据 ${data.evidence_count}`);
              pushTimeline("tool", `检索完成，证据 ${data.evidence_count}`);
            } else if (eventName === "workflow_started") {
              setStatusLine(`工作流运行中：${data.capability || "workflow"}`);
              pushTimeline("workflow", `开始工作流：${data.capability || "workflow"}`);
            } else if (eventName === "publish_plan_updated") {
              setStatusLine(`发布计划已更新：${data.plan_name}`);
              pushTimeline("plan", `计划已更新：${data.plan_name} · ${data.planned_tasks} tasks`);
              loadResources().catch(() => {});
            } else if (eventName === "workflow_completed") {
              setStatusLine(`工作流完成：${data.status}`);
              pushTimeline("workflow", `工作流完成：${data.status}`);
            } else if (eventName === "runtime_risk") {
              setRuntimeRisk(data.runtime_risk_summary || null);
              const trust = data.runtime_risk_summary?.trust_level || "unknown";
              setStatusLine(`本轮可信度：${trust}`);
              pushTimeline("risk", `可信度 ${trust}${data.runtime_risk_summary?.has_warnings ? " · 需核验" : ""}`);
            } else if (eventName === "result_ready") {
              setStatusLine(`结果已生成：${data.title}`);
              pushTimeline("result", `结果已生成：${data.title}`);
              loadResources().catch(() => {});
            } else if (eventName === "error") {
              setStreamError(data.message || "未知错误");
              setStatusLine("执行失败");
              pushTimeline("error", data.message || "未知错误");
            } else if (eventName === "done") {
              setSessionSummary(data.session_summary);
              setSessionId(data.session_summary?.session_id || "");
              if (data.response_text) {
                setMessages((prev) => [...prev, { role: "assistant", content: data.response_text }]);
              }
              pushTimeline("done", "本轮已结束");
              if (data.result_id) {
                setTimeout(() => navigate(`/results/${data.result_id}`), 500);
              }
            }
          },
        }
      );
    } catch (error) {
      setMessages((prev) => [...prev, { role: "assistant", content: `请求失败：${error.message}` }]);
      setStatusLine("请求失败");
    } finally {
      setLoading(false);
    }
  }

  async function handleCreatePlan() {
    if (!message.trim() || loading) return;
    setLoading(true);
    setPlanActionNote("");
    try {
      const payload = await createPlanFromConversation({
        message,
        use_spark: useSpark,
        use_real_tools: useRealTools,
      });
      setSessionSummary(payload.session_summary);
      setSessionId(payload.session_summary?.session_id || "");
      setSelectedPlan(payload.plan_detail);
      await loadResources();
      setStatusLine("已创建发布计划");
      setPlanActionNote(`已创建计划：${payload.plan_detail.plan.name}`);
    } catch (error) {
      setStatusLine(`计划创建失败：${error.message}`);
      setPlanActionNote(`计划创建失败：${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function handleSelectPlan(planId) {
    const detail = await fetchPlanDetail(planId);
    setSelectedPlan(detail);
  }

  async function handleExecutePlan(planId) {
    setLoading(true);
    setPlanActionNote("");
    try {
      const payload = await executePlan(planId, {
        force_all: true,
        use_spark: useSpark,
        use_real_tools: useRealTools,
      });
      setSelectedPlan(payload.plan_detail);
      await loadResources();
      setStatusLine(`已执行 ${payload.executed_count} 个计划任务`);
      setPlanActionNote(`本轮已执行 ${payload.executed_count} 个计划任务`);
    } catch (error) {
      setStatusLine(`计划执行失败：${error.message}`);
      setPlanActionNote(`计划执行失败：${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  function applyPrompt(text) {
    setMessage(text);
  }

  return (
    <div className="shell">
      <TopBar />
      <section className="hero-dashboard">
        <div className="hero-copy card">
          <div className="hero-kicker-row">
            <p className="eyebrow">Competition Workbench</p>
            <span className={`runtime-chip ${runtimeBadge === "真实模式" ? "real" : runtimeBadge === "部分降级" ? "partial" : "fallback"}`}>
              {runtimeBadge}
            </span>
          </div>
          <h1>吉康环境 AI 市场推广工作台</h1>
          <p className="hero-lead">
            面向公众号内容创作与发布计划，把自然语言输入自动路由为计划拆解、外部采集、RAG 生成、评审和导出结果。
          </p>
          <div className="hero-points">
            {modeSummaryLines.map((line) => (
              <span key={line} className="hero-point">
                {line}
              </span>
            ))}
          </div>
        </div>

        <div className="hero-panel card">
          <div className="section-head">
            <div>
              <p className="eyebrow">评分闭环</p>
              <h2>赛题关键能力</h2>
            </div>
            <span className="panel-tag">5 段主链</span>
          </div>
          <div className="loop-grid">
            {stageCards.map((item) => (
              <div key={item.key} className={`loop-card ${item.key}`}>
                <strong>{item.title}</strong>
                <span>{item.status}</span>
                <p>{item.detail}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="demo-ribbon card">
        <div className="demo-ribbon-head">
          <div>
            <p className="eyebrow">Live Status</p>
            <h2>当前演示状态</h2>
          </div>
          <span className="panel-tag">{statusLine}</span>
        </div>
        <div className="demo-grid">
          {demoStatusItems.map((item) => (
            <div key={item.label} className="demo-cell">
              <span>{item.label}</span>
              <strong>{item.value}</strong>
              <p>{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      <main className="workbench">
        <section className="chat-panel card">
          <div className="panel-head">
            <div>
              <p className="eyebrow">Conversation</p>
              <h2>对话与能力路由</h2>
              <p className="muted section-copy">
                输入一句自然语言，系统会先判断是问答、计划操作还是完整内容工作流，再分配到对应能力。
              </p>
            </div>
            <div className="status-pill">{statusLine}</div>
          </div>

          <div className="prompt-strip">
            {capabilityExamples.slice(0, 4).map((example) => (
              <button key={example} className="prompt-chip" type="button" onClick={() => applyPrompt(example)}>
                {example}
              </button>
            ))}
          </div>

          <form className="composer" onSubmit={handleSend}>
            <textarea
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder="例如：帮我生成一篇吉康环境技术创新介绍文章 / 下周一 09:00 发一篇低温干化技术方案公众号文章"
            />
            <div className="composer-footer">
              <div className="composer-toggles">
                <label><input type="checkbox" checked={useSpark} onChange={() => setUseSpark((v) => !v)} /> Spark LLM</label>
                <label><input type="checkbox" checked={useRealTools} onChange={() => setUseRealTools((v) => !v)} /> Real Tools</label>
              </div>
              <div className="composer-actions">
                <button type="button" className="ghost" onClick={handleCreatePlan}>仅创建计划</button>
                <button type="submit" disabled={loading}>发送并执行</button>
              </div>
            </div>
          </form>

          <div className="message-stream">
            {messages.length === 0 ? <EmptyState onApply={applyPrompt} /> : null}
            {messages.map((item, index) => (
              <article key={`${item.role}-${index}`} className={`bubble ${item.role}`}>
                <span>{item.role === "user" ? "用户输入" : "系统输出"}</span>
                <p>{item.content}</p>
              </article>
            ))}
          </div>
        </section>

        <aside className="side-panel">
          <section className="card side-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Execution Timeline</p>
                <h2>执行时间线</h2>
              </div>
              <span className="panel-tag">{timeline.length} 条</span>
            </div>
            {timeline.length ? (
              <div className="timeline">
                {timeline.map((item, index) => (
                  <div key={`${item.at}-${index}`} className={`timeline-item ${item.kind}`}>
                    <span>{item.at}</span>
                    <strong>{item.text}</strong>
                  </div>
                ))}
              </div>
            ) : (
              <p className="muted">发送消息后会显示路由、检索、工作流、结果与错误事件。</p>
            )}
          </section>

          <section className="card side-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Routing</p>
                <h2>当前能力决策</h2>
              </div>
              <span className="panel-tag">{routeDecision?.execution_mode || "等待中"}</span>
            </div>
            {routeDecision ? (
              <>
                <div className="meta-grid">
                  <Info label="Capability" value={routeDecision.capability_name} />
                  <Info label="Execution" value={routeDecision.execution_mode} />
                  <Info label="Confidence" value={String(routeDecision.confidence ?? "-")} />
                  <Info label="Reason" value={routeDecision.reason || "-"} />
                </div>
              </>
            ) : (
              <p className="muted">当前还没有 route decision。</p>
            )}
          </section>

          <section className="card side-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Session</p>
                <h2>会话摘要</h2>
              </div>
              <span className="panel-tag">{sessionSummary?.turns || 0} turns</span>
            </div>
            {sessionSummary ? (
              <div className="meta-grid">
                <Info label="Session" value={sessionSummary.session_id} />
                <Info label="Subject" value={sessionSummary.current_subject || "-"} />
                <Info label="Facet" value={sessionSummary.current_facet || "-"} />
                <Info label="Plan Tasks" value={String(sessionSummary.planned_tasks || 0)} />
              </div>
            ) : (
              <p className="muted">当前还没有会话摘要。</p>
            )}
            {activeRiskSummary ? (
              <div className="callout-list compact">
                <div className={`callout-row ${activeRiskSummary.has_warnings ? "warning-row" : ""}`}>
                  {`本轮可信度：${activeRiskSummary.trust_level || "unknown"} · external=${activeRiskSummary.external_retrieval_mode || "-"}`}
                </div>
                {activeRiskReasons.map((item, idx) => (
                  <div key={idx} className="callout-row warning-row">{item}</div>
                ))}
              </div>
            ) : null}
            {streamError ? <p className="error-text">{streamError}</p> : null}
            {notes.length ? (
              <div className="callout-list">
                {notes.slice(-4).map((note, idx) => (
                  <div key={idx} className="callout-row">
                    {note}
                  </div>
                ))}
              </div>
            ) : null}
          </section>

          <section className="card side-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Publish Plan</p>
                <h2>发布计划中心</h2>
              </div>
              <span className="panel-tag">{plans.length} 个计划</span>
            </div>

            <div className="stack-list">
              {plans.slice(0, 4).map((item) => (
                <button key={item.plan_id} className="mini-result" onClick={() => handleSelectPlan(item.plan_id)}>
                  <strong>{item.name}</strong>
                  <span>{item.audience || "未指定受众"}</span>
                  <span>planned {item.planned_tasks} · completed {item.completed_tasks} · failed {item.failed_tasks}</span>
                </button>
              ))}
            </div>

            {planActionNote ? <p className="plan-note">{planActionNote}</p> : null}

            {activePlanDetail ? (
              <div className="plan-detail">
                <div className="plan-detail-head">
                  <div>
                    <h3>{activePlanDetail.plan.name}</h3>
                    <p className="muted">{activePlanDetail.plan.goal || "未填写计划目标"}</p>
                  </div>
                  <button onClick={() => handleExecutePlan(activePlanDetail.plan.plan_id)} disabled={loading}>
                    执行当前计划
                  </button>
                </div>

                {activePlanStatus ? (
                  <div className="plan-stats">
                    <Info label="Total" value={String(activePlanStatus.task_count)} />
                    <Info label="Planned" value={String(activePlanStatus.planned)} />
                    <Info label="Triggered" value={String(activePlanStatus.triggered)} />
                    <Info label="Completed" value={String(activePlanStatus.completed)} />
                    <Info label="Failed" value={String(activePlanStatus.failed)} />
                    <Info label="Remaining" value={String(activePlanStatus.remaining_tasks)} />
                  </div>
                ) : null}

                <div className="plan-subsection">
                  <div className="section-head compact">
                    <h3>任务拆分</h3>
                    <span>{activePlanTasks.length} 条</span>
                  </div>
                  <div className="stack-list">
                    {activePlanTasks.slice(0, 4).map((task) => (
                      <div key={task.planned_task_id} className="task-chip">
                        <strong>{task.topic}</strong>
                        <span>{task.status} · {task.scheduled_for}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="plan-subsection">
                  <div className="section-head compact">
                    <h3>最近执行</h3>
                    {activePlanStatus?.latest_result_detail_url ? (
                      <Link to={activePlanStatus.latest_result_detail_url}>查看结果</Link>
                    ) : null}
                  </div>
                  {latestPlanRun ? (
                    <div className="plan-run-card">
                      <strong>{latestPlanRun.result_title || "最近一次运行结果"}</strong>
                      <span>
                        status={latestPlanRun.workflow_status || "-"} · finished={latestPlanRun.finished_at || "-"}
                      </span>
                    </div>
                  ) : (
                    <p className="muted">当前还没有计划执行记录。</p>
                  )}
                </div>
              </div>
            ) : null}
          </section>

          <section className="card side-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Delivery Package</p>
                <h2>结果与评审</h2>
              </div>
              <Link to={latestResultCard ? `/results/${latestResultCard.result_id}` : "/"}>查看详情</Link>
            </div>

            {latestResultCard ? (
              <div className="result-spotlight">
                <div className="result-spotlight-head">
                  <p className="eyebrow">Latest Package</p>
                  <span className="score-badge">score {latestResultCard.score}</span>
                </div>
                <h3>{latestResultCard.title}</h3>
                <div className="result-chip-row">
                  <span className="result-chip">{latestResultNeedsAttention ? "需人工核验" : latestResultCard.mode_badge}</span>
                  <span className="result-chip">coverage {latestResultCard.source_coverage_count}</span>
                  <span className="result-chip">{latestResultCard.passed ? "passed" : "needs review"}</span>
                  {latestResultNeedsAttention ? (
                    <span className="result-chip warning">
                      {latestResultCard.trust_level === "low" ? "低可信结果" : "需人工核验"}
                    </span>
                  ) : null}
                </div>
                {latestWarningReasons.length ? (
                  <div className="callout-list compact">
                    {latestWarningReasons.slice(0, 3).map((item, index) => (
                      <div key={index} className="callout-row warning-row">{item}</div>
                    ))}
                  </div>
                ) : null}
                <div className="result-actions">
                  <button className="mini-result primary" onClick={() => navigate(`/results/${latestResultCard.result_id}`)}>
                    打开完整文章包
                  </button>
                </div>
              </div>
            ) : (
              <p className="muted">当前还没有可展示的文章 package。</p>
            )}

            <div className="stack-list">
              {results
                .filter((item) => item.result_id !== latestResultCard?.result_id)
                .slice(0, 3)
                .map((item) => (
                  <button key={item.result_id} className="mini-result" onClick={() => navigate(`/results/${item.result_id}`)}>
                    <strong>{item.title}</strong>
                    <span>
                      {(item.has_warnings ? "需核验" : item.mode_badge)} · score {item.score}
                    </span>
                  </button>
                ))}
            </div>
          </section>
        </aside>
      </main>
    </div>
  );
}

function ResultPage() {
  const { resultId } = useParams();
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    fetchResultDetail(resultId)
      .then((payload) => {
        if (mounted) setResult(payload);
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });
    return () => {
      mounted = false;
    };
  }, [resultId]);

  if (loading) {
    return (
      <div className="shell">
        <TopBar />
        <main className="result-page card"><p className="muted">正在加载结果页…</p></main>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="shell">
        <TopBar />
        <main className="result-page card"><p className="muted">结果不存在。</p></main>
      </div>
    );
  }

  const coverageEntries = result.evidence_digest.external_source_coverage || [];
  const primaryCitations = result.evidence_digest.primary_citations || [];
  const externalSources = result.evidence_digest.external_sources || [];
  const internalSources = result.evidence_digest.internal_sources || [];
  const evaluation = result.evaluation || { strengths: [], issues: [], revision_actions: [] };
  const runtimeSummary = result.runtime_summary || {};
  const warningReasons = result.warning_reasons || [];
  const talkingPoints = result.presentation_summary?.demo_talking_points || [];
  const coverageHighlights = result.presentation_summary?.coverage_highlights || [];
  const resultNeedsAttention =
    (result.evidence_digest.source_coverage_count || 0) <= 0 ||
    ["none", "mock_external"].includes(runtimeSummary.external_retrieval_mode) ||
    (runtimeSummary.warnings || []).length > 0;

  return (
    <div className="shell">
      <TopBar />
      <main className="result-page">
        <section className="result-hero card">
          <div className="result-hero-copy">
            <div className="hero-kicker-row">
              <p className="eyebrow">Generated Article Package</p>
              <span className={`runtime-chip ${result.presentation_summary.mode_badge === "真实模式" ? "real" : result.presentation_summary.mode_badge === "部分降级" ? "partial" : "fallback"}`}>
                {resultNeedsAttention ? "需人工核验" : result.presentation_summary.mode_badge}
              </span>
            </div>
            <h1>{result.title}</h1>
            <p className="hero-lead">
              面向 {result.audience || "目标受众"} 的 {result.channel || "内容交付"}，已完成正文、配图占位、评审结果与来源覆盖摘要。
            </p>
            {resultNeedsAttention ? (
              <p className="warning-copy">
                当前结果存在明显验收风险：外部来源覆盖不足、检索模式降级，或运行告警未消除。不能直接视为真实可用结果。
              </p>
            ) : null}
            {warningReasons.length ? (
              <div className="callout-list compact">
                {warningReasons.map((item, index) => (
                  <div key={index} className="callout-row warning-row">{item}</div>
                ))}
              </div>
            ) : null}
            <div className="result-metrics">
              <MetricCard label="Reviewer Score" value={String(result.evaluation.score)} detail={resultNeedsAttention ? "分数不代表真实质量" : result.evaluation.passed ? "通过" : "需修改"} />
              <MetricCard label="外部来源覆盖" value={String(result.evidence_digest.source_coverage_count)} detail={`${coverageEntries.length} 个来源摘要`} />
              <MetricCard label="主证据条数" value={String(primaryCitations.length)} detail="章节主证据映射" />
              <MetricCard
                label="结果可信度"
                value={result.trust_level === "low" ? "Low" : result.trust_level === "medium" ? "Medium" : "High"}
                detail={resultNeedsAttention ? "需要人工核验" : "当前结果可直接演示"}
              />
            </div>
          </div>

          <div className="result-hero-cover">
            <div className="cover-shell framed">
              <img src={`/api/results/${result.package_id}/artifact?artifact=cover_svg`} alt={result.cover_asset.cover_title} />
            </div>
            <div className="cover-meta">
              <strong>{result.cover_asset.cover_title}</strong>
              <span>{result.cover_asset.visual_direction}</span>
              <span>{(result.cover_asset.palette || []).join(" / ")}</span>
            </div>
          </div>
        </section>

        <section className="result-summary-grid">
          <section className="card side-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Talk Track</p>
                <h2>答辩讲解点</h2>
              </div>
            </div>
            <div className="callout-list">
              {talkingPoints.length ? (
                talkingPoints.map((item, index) => <div key={index} className="callout-row">{item}</div>)
              ) : (
                <div className="callout-row">当前 package 未提供额外讲解点。</div>
              )}
            </div>
          </section>

          <section className="card side-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Runtime Summary</p>
                <h2>运行模式说明</h2>
              </div>
            </div>
            <div className="meta-grid">
              <Info label="Planner" value={runtimeSummary.planner_mode} />
              <Info label="Writer" value={runtimeSummary.writer_mode} />
              <Info label="Reviewer" value={runtimeSummary.reviewer_mode} />
              <Info label="External" value={runtimeSummary.external_retrieval_mode} />
            </div>
            {(runtimeSummary.warnings || []).length ? (
              <div className="callout-list">
                {runtimeSummary.warnings.map((item, index) => <div key={index} className="callout-row warning-row">{item}</div>)}
              </div>
            ) : null}
          </section>
        </section>

        <section className="result-grid">
          <article className="card article-card">
            <div className="section-head">
              <div>
                <p className="eyebrow">Article Body</p>
                <h2>正文内容</h2>
              </div>
              <span className="panel-tag">{result.topic}</span>
            </div>
            <div className="markdown-body">
              <ReactMarkdown>{result.body_markdown}</ReactMarkdown>
            </div>
          </article>

          <aside className="result-sidebar">
            <section className="card side-card">
              <div className="section-head">
                <div>
                  <p className="eyebrow">Review</p>
                  <h2>评审结果</h2>
                </div>
                <span className="score-badge">score {result.evaluation.score}</span>
              </div>
              <div className="review-columns">
                <ListBlock title="优点" items={evaluation.strengths} emptyText="暂无优点摘要" />
                <ListBlock title="问题" items={evaluation.issues} emptyText="暂无问题摘要" />
                <ListBlock title="修改建议" items={evaluation.revision_actions} emptyText="暂无修改建议" />
              </div>
            </section>

            <section className="card side-card">
              <div className="section-head">
                <div>
                  <p className="eyebrow">Evidence Mapping</p>
                  <h2>章节主证据</h2>
                </div>
                <span className="panel-tag">{primaryCitations.length} 条</span>
              </div>
              <div className="stack-list">
                {primaryCitations.length ? (
                  primaryCitations.map((item, index) => (
                    <div key={`${item.section_heading}-${index}`} className="citation-card">
                      <strong>{item.section_heading}</strong>
                      <span>{item.title}</span>
                      <span>{item.source_name} · {item.doc_subtype || "未标注 subtype"}</span>
                    </div>
                  ))
                ) : (
                  <p className="muted">当前没有主证据映射。</p>
                )}
              </div>
            </section>

            <section className="card side-card">
              <div className="section-head">
                <div>
                  <p className="eyebrow">Coverage</p>
                  <h2>真实来源覆盖</h2>
                </div>
                <span className="panel-tag">{result.evidence_digest.source_coverage_count} 个命中</span>
              </div>
              <div className="stack-list">
                {coverageEntries.length ? (
                  coverageEntries.map((item) => (
                    <div key={item.source_id} className={`coverage-card ${item.coverage_hit ? "hit" : "miss"}`}>
                      <div className="coverage-card-head">
                        <strong>{item.source_name}</strong>
                        <span>{item.coverage_hit ? "hit" : "miss"}</span>
                      </div>
                      <p>{item.source_category} · matched {item.matched_items}</p>
                      <p>{(item.matched_doc_subtypes || []).join(" / ") || "无 subtype 命中"}</p>
                    </div>
                  ))
                ) : (
                  <p className="muted">当前没有 coverage 详情。</p>
                )}
              </div>
            </section>

            <section className="card side-card">
              <div className="section-head">
                <div>
                  <p className="eyebrow">Sources</p>
                  <h2>内部 / 外部证据摘要</h2>
                </div>
              </div>
              <div className="dual-source-grid">
                <SourceColumn title="内部知识" items={internalSources} />
                <SourceColumn title="外部来源" items={externalSources} />
              </div>
            </section>

            <section className="card side-card">
              <div className="section-head">
                <div>
                  <p className="eyebrow">Highlights</p>
                  <h2>Coverage 说明</h2>
                </div>
              </div>
              <div className="callout-list">
                {(coverageHighlights.length ? coverageHighlights.map((item) => item.summary_line) : result.evidence_digest.coverage_report_lines).slice(0, 8).map((line, index) => (
                  <div key={index} className="callout-row">{line}</div>
                ))}
              </div>
            </section>

            <section className="card side-card">
              <div className="section-head">
                <div>
                  <p className="eyebrow">Artifacts</p>
                  <h2>导出入口</h2>
                </div>
              </div>
              <div className="stack-list">
                <a className="mini-result" href={`/api/results/${result.package_id}/artifact?artifact=json`} target="_blank" rel="noreferrer">
                  <strong>package.json</strong>
                  <span>结构化交付结果</span>
                </a>
                <a className="mini-result" href={`/api/results/${result.package_id}/artifact?artifact=markdown`} target="_blank" rel="noreferrer">
                  <strong>article.md</strong>
                  <span>公众号正文 Markdown</span>
                </a>
                <a className="mini-result" href={`/api/results/${result.package_id}/html`} target="_blank" rel="noreferrer">
                  <strong>display.html</strong>
                  <span>旧版导出原稿预览</span>
                </a>
              </div>
            </section>
          </aside>
        </section>
      </main>
    </div>
  );
}

function TopBar() {
  const location = useLocation();
  return (
    <header className="topbar">
      <Link to="/" className="brand">
        <span className="brand-mark">Q</span>
        <div>
          <strong>千里眼</strong>
          <small>Jikang Promotion OS</small>
        </div>
      </Link>
      <nav>
        <Link to="/" className={location.pathname === "/" ? "active" : ""}>工作台</Link>
        <Link to="/" className={location.pathname.startsWith("/results") ? "active" : ""}>结果页</Link>
      </nav>
    </header>
  );
}

function Info({ label, value }) {
  return (
    <div className="info-block">
      <span>{label}</span>
      <strong>{value || "-"}</strong>
    </div>
  );
}

function MetricCard({ label, value, detail }) {
  return (
    <div className="metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
      <p>{detail}</p>
    </div>
  );
}

function ListBlock({ title, items, emptyText }) {
  return (
    <div className="list-block">
      <h3>{title}</h3>
      {items?.length ? (
        <ul className="notes dense">
          {items.map((item, index) => (
            <li key={`${title}-${index}`}>{item}</li>
          ))}
        </ul>
      ) : (
        <p className="muted">{emptyText}</p>
      )}
    </div>
  );
}

function SourceColumn({ title, items }) {
  return (
    <div className="source-column">
      <h3>{title}</h3>
      <div className="stack-list compact-stack">
        {items?.length ? (
          items.slice(0, 4).map((item, index) => (
            <div key={`${title}-${index}`} className="source-card">
              <strong>{item.title}</strong>
              <span>{item.source_name}</span>
              <span>{item.doc_subtype || "未标注 subtype"}</span>
              {item.url ? <a href={item.url} target="_blank" rel="noreferrer">{item.url}</a> : null}
            </div>
          ))
        ) : (
          <p className="muted">暂无来源摘要。</p>
        )}
      </div>
    </div>
  );
}

function EmptyState({ onApply }) {
  const samples = [
    "帮我生成一篇吉康环境技术创新介绍文章",
    "帮我生成一篇污泥低温干化设备优势解读文章",
    "帮我生成一篇吉康环境客户案例介绍文章",
    "下周一 09:00 发一篇低温干化技术方案公众号文章",
    "查看刚才的发布计划",
    "当前计划状态怎样",
    "热泵安装、维修、存储和运输技术要求标准的核心要求是什么？",
  ];

  return (
    <div className="empty-state">
      <p>当前工作台支持企业内容生成、发布计划、标准问答三类主入口，不只针对热泵政策题。</p>
      <div className="prompt-list">
        {samples.map((item) => (
          <button key={item} className="prompt-chip" type="button" onClick={() => onApply(item)}>
            {item}
          </button>
        ))}
      </div>
    </div>
  );
}

export default App;
