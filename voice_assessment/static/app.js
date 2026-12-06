const form = document.querySelector("#voice");
const audio = document.querySelector("#audio");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const emptyState = document.querySelector("#empty-state");
const transcript = document.querySelector("#transcript");
const reply = document.querySelector("#response");
const submit = form.querySelector('button[type="submit"]');
const clear = form.querySelector('button[type="reset"]');

function showStatus(message, state) {
  status.textContent = message;
  status.dataset.state = state;
}

fetch("/api/configuration")
  .then(response => {
    if (!response.ok) throw new Error("Configuration unavailable");
    return response.json();
  })
  .then(({ variant }) => {
    document.querySelector("#model").textContent = "Model configuration: " + variant;
  })
  .catch(() => {
    document.querySelector("#model").textContent = "Could not reach the local app.";
  });

function resetResults() {
  results.hidden = true;
  emptyState.hidden = false;
  transcript.textContent = "";
  reply.textContent = "";
  showStatus("", "");
}

form.addEventListener("reset", resetResults);
form.addEventListener("submit", async event => {
  event.preventDefault();
  resetResults();
  const file = audio.files[0];
  if (!file) return;
  showStatus("Transcribing and generating locally…", "processing");
  form.setAttribute("aria-busy", "true");
  audio.disabled = true;
  submit.disabled = true;
  clear.disabled = true;
  const started = performance.now();
  try {
    const response = await fetch("/api/voice", {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: file,
    });
    const data = await response.json();
    if (!response.ok) {
      showStatus(data.error, "error");
      return;
    }
    transcript.textContent = data.transcript;
    reply.textContent = data.response;
    emptyState.hidden = true;
    results.hidden = false;
    showStatus("Completed in " + ((performance.now() - started) / 1000).toFixed(2) + " s.", "success");
  } catch (error) {
    showStatus("The local app could not process this request.", "error");
  } finally {
    audio.disabled = false;
    submit.disabled = false;
    clear.disabled = false;
    form.removeAttribute("aria-busy");
  }
});
