const form = document.querySelector("#voice");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const submit = form.querySelector('button[type="submit"]');
const clear = form.querySelector('button[type="reset"]');

fetch("/api/configuration")
  .then(response => response.json())
  .then(({ variant }) => {
    document.querySelector("#model").textContent = "Model configuration: " + variant;
  })
  .catch(() => {
    status.textContent = "Could not reach the local app.";
  });

function resetResults() {
  results.hidden = true;
  document.querySelector("#transcript").textContent = "";
  document.querySelector("#response").textContent = "";
  status.textContent = "";
}

form.addEventListener("reset", resetResults);
form.addEventListener("submit", async event => {
  event.preventDefault();
  resetResults();
  const file = document.querySelector("#audio").files[0];
  if (!file) return;
  status.textContent = "Transcribing and generating locally…";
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
      status.textContent = data.error;
      return;
    }
    document.querySelector("#transcript").textContent = data.transcript;
    document.querySelector("#response").textContent = data.response;
    status.textContent = "Completed in " + ((performance.now() - started) / 1000).toFixed(2) + " s.";
    results.hidden = false;
  } catch (error) {
    status.textContent = "The local app could not process this request.";
  } finally {
    submit.disabled = false;
    clear.disabled = false;
  }
});
