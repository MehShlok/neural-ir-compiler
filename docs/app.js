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
  for (const language of ["Python", "Java"]) {
    const card = element("article", "");
    card.className = "result";
    card.append(element("h3", language));
    try {
      const result = runLoop(language, byId(language.toLowerCase()).value, byId("bound").valueAsNumber);
      runs.push(result);
      card.append(element("p", "Endpoint vector (start, offset) = (" + result.start + ", " + result.offset + ")"),
        element("code", "Set counter to " + result.start + " → while counter < " + result.stop + " → print → add 1 → repeat. Otherwise halt."),
        element("h4", "Output"), element("pre", result.output.join("\n") || "(no output)"));
    } catch (error) { card.append(element("p", error.message)); }
    results.append(card);
  }
  byId("status").textContent = runs.length < 2 ? "Check the inputs" :
    runs[0].output.join(",") === runs[1].output.join(",") ? "Outputs match for this input" : "Outputs differ for this input";
}
byId("demo").addEventListener("submit", run);
run();
