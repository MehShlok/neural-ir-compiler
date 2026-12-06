"use strict";
const byId = id => document.getElementById(id);
function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
function run(event) {
  event?.preventDefault();
  const results = byId("results");
  results.replaceChildren();
  const runs = [];
  currentRuns = {};
  for (const language of ["Python", "Java"]) {
    const card = element("article", "");
    card.className = "result";
    card.append(element("h3", language));
    try {
      const result = runLoop(language, byId(language.toLowerCase()).value, byId("bound").valueAsNumber);
      runs.push(result);
      currentRuns[language] = result;
      card.append(element("p", "Encoded vector [" + result.z.map(v => v.toFixed(3)).join(", ") + "]"), element("p", "Decoded (start, offset) = (" + result.start + ", " + result.offset + ")"),
        element("code", "Set counter to " + result.start + " → while counter < " + result.stop + " → print → add 1 → repeat. Otherwise halt."),
        element("h4", "Output"), element("pre", result.output.join("\n") || "(no output)"));
    } catch (error) { card.append(element("p", error.message)); }
    results.append(card);
  }
  drawPlane(currentRuns, byId("bound").valueAsNumber);
  byId("status").textContent = runs.length < 2 ? "Check the inputs" :
    runs[0].output.join(",") === runs[1].output.join(",") ? "Outputs match for this input" : "Outputs differ for this input";
}
let currentRuns = {};
byId("move").addEventListener("input", () => drawPlane(currentRuns, lastBound));
byId("compare").addEventListener("click", () => {
  byId("java").value = byId("java").defaultValue.replace("<=", "<");
  byId("python").value = byId("python").defaultValue;
  byId("bound").value = 10;
  byId("move").value = 0;
  run();
});
byId("demo").addEventListener("submit", run);
run();
