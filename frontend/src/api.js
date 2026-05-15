const API_BASE = "";

async function readJson(response) {
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

export async function fetchResults() {
  const response = await fetch(`${API_BASE}/api/results`);
  return readJson(response);
}

export async function fetchResultDetail(resultId) {
  const response = await fetch(`${API_BASE}/api/results/${resultId}`);
  return readJson(response);
}

export async function fetchPlans() {
  const response = await fetch(`${API_BASE}/api/plans`);
  return readJson(response);
}

export async function fetchPlanDetail(planId) {
  const response = await fetch(`${API_BASE}/api/plans/${planId}`);
  return readJson(response);
}

export async function executePlan(planId, body = {}) {
  const response = await fetch(`${API_BASE}/api/plans/${planId}/execute`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return readJson(response);
}

export async function createPlanFromConversation(body) {
  const response = await fetch(`${API_BASE}/api/plans/from-conversation`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return readJson(response);
}

export async function streamConversation(body, handlers) {
  const response = await fetch(`${API_BASE}/api/conversation/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";

    for (const chunk of chunks) {
      const eventMatch = chunk.match(/^event:\s*(.+)$/m);
      const dataMatch = chunk.match(/^data:\s*(.+)$/m);
      if (!eventMatch || !dataMatch) continue;
      const event = eventMatch[1].trim();
      const data = JSON.parse(dataMatch[1]);
      handlers?.onEvent?.(event, data);
    }
  }
}
