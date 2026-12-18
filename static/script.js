let currentThreadId = localStorage.getItem("travel_thread_id") || null;
let latestAnswerMarkdown = "";
let waitingForApproval = false;

let pipeline = [];          // every step of this run, in order
let agentStatus = {};       // step -> "pending" | "running" | "waiting" | "done"

const AGENT_LABELS = {
  supervisor: "🧭 Supervisor",
  guardrail_blocked: "🛡️ Guardrail",
  human_approval: "👤 Human Review",
  final_agent: "✅ Final Agent",
  flight_agent: "✈️ Flight Agent",
  hotel_agent: "🏨 Hotel Agent",
  weather_agent: "🌦️ Weather Agent",
  budget_agent: "💰 Budget Agent",
  itinerary_agent: "🗓️ Itinerary Agent"
};

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");
  const changeBtn = document.getElementById("changeBtn");

  sendBtn.disabled = isLoading;
  approveBtn.disabled = isLoading;
  reviseBtn.disabled = isLoading;
  changeBtn.disabled = isLoading;

  if (isLoading && mode === "draft") {
    btnText.classList.add("hidden");
    btnLoader.classList.remove("hidden");
  } else {
    btnText.classList.remove("hidden");
    btnLoader.classList.add("hidden");
  }
}

function showError(message) {
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideError() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function renderMarkdown(element, markdown) {
  if (typeof marked !== "undefined") {
    element.innerHTML = marked.parse(markdown || "");
  } else {
    element.innerText = markdown || "";
  }
}

function renderPipeline() {
  const chips = document.getElementById("agentChips");
  chips.innerHTML = "";

  pipeline.forEach((agent) => {
    const status = agentStatus[agent] || "pending";
    const icon = { done: "✓ ", running: "⏳ ", waiting: "⏸ " }[status] || "";
    const chip = document.createElement("span");
    chip.className = `agent-chip ${status}`;
    chip.textContent = icon + (AGENT_LABELS[agent] || agent);
    chips.appendChild(chip);
  });
}

function startPipeline() {
  pipeline = ["supervisor"];
  agentStatus = {};
  document.getElementById("supervisorReasoning").textContent = "Supervisor is choosing agents...";
  document.getElementById("workflowSection").classList.remove("hidden");
  renderPipeline();
}

// Handle one progress event sent by the backend (see _stream_events in backend.py).
function handleEvent(event) {
  if (event.event === "error") {
    throw new Error(event.error || "Something went wrong.");
  }

  if (event.event === "thread") {
    currentThreadId = event.thread_id;
    localStorage.setItem("travel_thread_id", currentThreadId);
  } else if (event.event === "plan") {
    pipeline = event.guardrail_allowed === false
      ? ["supervisor", "guardrail_blocked"]
      : ["supervisor", ...event.selected_agents, "human_approval", "final_agent"];
    showWorkflow(event);
  } else if (event.event === "running") {
    agentStatus[event.agent] = "running";
  } else if (event.event === "waiting") {
    agentStatus[event.agent] = "waiting";
  } else if (event.event === "done") {
    agentStatus[event.agent] = "done";
  }

  renderPipeline();
}

// Read the response line by line (one JSON event per line) and return the final result.
async function readEvents(response) {
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || "Something went wrong.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result = null;

  const handleLine = (line) => {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.event === "result") {
      result = event;
    } else {
      handleEvent(event);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    lines.forEach(handleLine);
  }
  handleLine(buffer);

  if (!result) {
    throw new Error("The connection closed before the plan was ready.");
  }
  return result;
}

function showWorkflow(data) {
  const section = document.getElementById("workflowSection");
  const reasoning = document.getElementById("supervisorReasoning");
  const guardrailBadge = document.getElementById("guardrailBadge");

  reasoning.textContent = data.supervisor_reasoning || "Supervisor routing completed.";

  if (data.guardrail_allowed === false) {
    guardrailBadge.textContent = "Guardrail blocked";
    guardrailBadge.classList.add("blocked");
  } else {
    guardrailBadge.textContent = "Guardrail passed";
    guardrailBadge.classList.remove("blocked");
  }

  section.classList.remove("hidden");
}

function showBudget(markdown) {
  const section = document.getElementById("budgetSection");
  if (!markdown) {
    section.classList.add("hidden");
    return;
  }
  renderMarkdown(document.getElementById("budgetBox"), markdown);
  section.classList.remove("hidden");
}

function showResult(answer, threadId, isDraft = false, title = "") {
  latestAnswerMarkdown = answer || "";

  const resultSection = document.getElementById("resultSection");
  const resultBox = document.getElementById("resultBox");
  const threadInfo = document.getElementById("threadInfo");
  const resultTitle = document.getElementById("resultTitle");

  renderMarkdown(resultBox, latestAnswerMarkdown);
  threadInfo.textContent = `Thread ID: ${threadId}`;
  resultTitle.textContent = title || (isDraft ? "Draft Travel Plan" : "Your Final AI Travel Plan");
  resultSection.classList.remove("hidden");

  resultSection.scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}

function showApproval(data) {
  waitingForApproval = true;
  const section = document.getElementById("approvalSection");
  const approvalRequest = document.getElementById("approvalRequest");
  approvalRequest.textContent = data.approval_request ||
    "Approve the draft or provide feedback before the final plan is generated.";
  section.classList.remove("hidden");
}

function newTrip() {
  currentThreadId = null;
  localStorage.removeItem("travel_thread_id");
  hideApproval();
  hideError();
  ["workflowSection", "resultSection", "budgetSection", "changeSection"].forEach((id) =>
    document.getElementById(id).classList.add("hidden")
  );
  document.getElementById("userInput").value = "";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// A plan can be changed only once it is final (not a draft and not a blocked request).
function showChangeBox(show) {
  document.getElementById("changeSection").classList.toggle("hidden", !show);
  document.getElementById("changeFeedback").value = "";
}

function hideApproval() {
  waitingForApproval = false;
  document.getElementById("approvalSection").classList.add("hidden");
  document.getElementById("approvalFeedback").value = "";
}

async function sendMessage() {
  hideError();

  if (waitingForApproval) {
    showError("Please approve or revise the current draft before starting another plan.");
    return;
  }

  const input = document.getElementById("userInput");
  const message = input.value.trim();

  if (!message) {
    showError("Please enter your travel request first.");
    return;
  }

  setLoading(true, "draft");
  startPipeline();
  showChangeBox(false);

  try {
    const response = await fetch("/api/travel/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        message: message,
        thread_id: null  // every new request is a new trip; changes go through /api/travel/revise
      })
    });

    const data = await readEvents(response);

    showWorkflow(data);
    showBudget(data.budget_results);

    if (data.requires_approval) {
      showResult(data.itinerary || data.answer, data.thread_id, true);
      showApproval(data);
    } else {
      hideApproval();
      const blocked = data.guardrail_allowed === false;
      showResult(data.answer, data.thread_id, false, blocked ? "Request not supported" : "");
      showChangeBox(!blocked);
    }
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "draft");
  }
}

async function submitApproval(approved) {
  hideError();

  if (!currentThreadId || !waitingForApproval) {
    showError("There is no draft waiting for approval.");
    return;
  }

  const feedbackInput = document.getElementById("approvalFeedback");
  const feedback = feedbackInput.value.trim();

  if (!approved && !feedback) {
    showError("Please enter revision feedback before requesting changes.");
    feedbackInput.focus();
    return;
  }

  setLoading(true, "approval");

  try {
    document.getElementById("approvalSection").classList.add("hidden");
    const response = await fetch("/api/travel/approve/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        thread_id: currentThreadId,
        approved: approved,
        feedback: feedback
      })
    });

    const data = await readEvents(response);

    showWorkflow(data);
    hideApproval();
    showBudget(data.budget_results);
    showResult(data.answer, data.thread_id, false);
    showChangeBox(true);
  } catch (error) {
    document.getElementById("approvalSection").classList.remove("hidden");
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}

async function submitChange() {
  hideError();

  const feedback = document.getElementById("changeFeedback").value.trim();
  if (!currentThreadId || !feedback) {
    showError("Please describe the change you want.");
    return;
  }

  setLoading(true, "approval");

  try {
    const response = await fetch("/api/travel/revise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: currentThreadId, feedback: feedback })
    });
    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(data.error || "Could not update the plan.");
    }

    showResult(data.answer, data.thread_id, false, "Your Updated Travel Plan");
    showChangeBox(true);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}

function copyResult() {
  const resultBox = document.getElementById("resultBox");
  const text = resultBox.innerText;

  if (!text) {
    return;
  }

  navigator.clipboard.writeText(text)
    .then(() => {
      const copyBtn = document.querySelector(".copy-btn");
      const oldText = copyBtn.textContent;
      copyBtn.textContent = "Copied!";

      setTimeout(() => {
        copyBtn.textContent = oldText;
      }, 1400);
    })
    .catch(() => {
      showError("Could not copy result.");
    });
}

function downloadPDF() {
  const pdfContent = document.getElementById("pdfContent");

  if (!latestAnswerMarkdown || !pdfContent) {
    showError("No travel plan available to download.");
    return;
  }

  const downloadBtn = document.querySelector(".download-btn");
  const oldText = downloadBtn.textContent;
  downloadBtn.textContent = "Preparing PDF...";
  downloadBtn.disabled = true;

  const options = {
    margin: 0.5,
    filename: "ai-travel-plan.pdf",
    image: {
      type: "jpeg",
      quality: 0.98
    },
    html2canvas: {
      scale: 2,
      useCORS: true,
      backgroundColor: "#ffffff"
    },
    jsPDF: {
      unit: "in",
      format: "a4",
      orientation: "portrait"
    },
    pagebreak: {
      mode: ["avoid-all", "css", "legacy"]
    }
  };

  html2pdf()
    .set(options)
    .from(pdfContent)
    .save()
    .then(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
    })
    .catch(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
      showError("Could not download PDF.");
    });
}

document.addEventListener("keydown", function(event) {
  if (event.ctrlKey && event.key === "Enter") {
    sendMessage();
  }
});