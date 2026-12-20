/*
  frontend/app.js: what the page does. It sends the review to the back end, shows the answer with two
  latencies, draws how each word pushed the decision, keeps a history, counts characters and shows
  whether the API is up.
  Where it fits: index.html loads this file. Each request goes to /api/... on the same address as the page;
  nginx (frontend/nginx.conf) passes it on to the back end without the /api prefix (/api/predict -> /predict).
  The history lives only in the variable `history` below: refreshing the page clears it.
  No localStorage and no back-end storage are used.

  JavaScript has no named arguments like Python. Where a function takes several settings, they are passed
  as one object with named properties, for example fetch(url, { method: "POST", ... }).
*/

// "use strict": turns some silent mistakes into errors, which makes bugs easier to find
"use strict";

// The longest review the API accepts, the same number as MAX_REVIEW_CHARACTERS in the back end's config.py
const MAX_REVIEW_CHARACTERS = 5000;

// The colours of the two directions, as red-green-blue numbers, so that we can add an opacity to them
const POSITIVE_RGB = "30, 158, 60";
const NEGATIVE_RGB = "228, 0, 43";
const NEUTRAL_RGB = "107, 107, 107";

// document.getElementById("...") finds the element with that id in index.html; const: a name that is not reassigned
const reviewInput = document.getElementById("review-input");
const characterCount = document.getElementById("character-count");
const predictButton = document.getElementById("predict-button");
const errorMessage = document.getElementById("error-message");
const apiStatus = document.getElementById("api-status");
const apiStatusText = document.getElementById("api-status-text");
const resultEmpty = document.getElementById("result-empty");
const resultBody = document.getElementById("result-body");
const resultLabel = document.getElementById("result-label");
const resultProbability = document.getElementById("result-probability");
const resultBar = document.getElementById("result-bar");
const thresholdMark = document.getElementById("threshold-mark");
const modelLatency = document.getElementById("model-latency");
const roundTripLatency = document.getElementById("round-trip-latency");
const resultThreshold = document.getElementById("result-threshold");
const explainCard = document.getElementById("explain-card");
const reviewReading = document.getElementById("review-reading");
const flow = document.getElementById("flow");
const flowEquation = document.getElementById("flow-equation");
const historyList = document.getElementById("history-list");

// The history of this visit: an array (a list) of results, newest first. It exists only in memory.
const history = [];

// --- Small helpers for text ---------------------------------------------------------------------------------

// Turns 0.896 into "89.6 %". toFixed(1) keeps one decimal place.
function asPercent(probability) {
  return (probability * 100).toFixed(1) + " %";
}

// Turns a duration in milliseconds into short text: "0.43 ms" below 10 ms, "12 ms" from 10 ms on.
function asMilliseconds(milliseconds) {
  return (milliseconds < 10 ? milliseconds.toFixed(2) : milliseconds.toFixed(0)) + " ms";
}

// Writes a push with its sign: 0.4731 -> "+0.47", -0.39 -> "−0.39" (a real minus sign, easier to read)
function signed(value) {
  return (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(2);
}

// --- Talking to the back end ------------------------------------------------------------------------------

// Asks GET /api/health whether the back end is up, and colours the dot in the top bar.
async function checkApi() {
  try {
    const response = await fetch("/api/health");
    // classList.toggle(name, condition): add the class when the condition is true, remove it otherwise
    apiStatus.classList.toggle("online", response.ok);
    apiStatus.classList.toggle("offline", !response.ok);
    apiStatusText.textContent = response.ok ? "API online" : "API not ready";
  } catch (error) {
    // fetch fails without any answer when the network is down
    apiStatus.classList.remove("online");
    apiStatus.classList.add("offline");
    apiStatusText.textContent = "API offline";
  }
}

// Sends one review to the back end. Returns its answer and the round-trip time in milliseconds.
// async: the function can wait for slow work (the network) with `await` without freezing the page.
async function requestPrediction(text) {
  // performance.now(): the browser's clock in milliseconds; the difference of two readings is a duration
  const started = performance.now();
  // fetch(url, options) sends an HTTP request. The options object names its settings:
  //   method: "POST", because we send data;
  //   headers: the body is JSON;
  //   body: the data itself; JSON.stringify turns the JavaScript object into a JSON text.
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: text }),
  });
  // response.ok is true for the status codes 200 to 299; anything else is an error (for example 422 for an empty text)
  if (!response.ok) {
    throw new Error("The back end answered with status " + response.status + ".");
  }
  // response.json() reads the answer and turns the JSON text into a JavaScript object (see /docs for its schema)
  const result = await response.json();
  // the round trip ends when the whole answer has arrived and been read
  const roundTripMs = performance.now() - started;
  return { result: result, roundTripMs: roundTripMs };
}

// --- The result card --------------------------------------------------------------------------------------

function showResult(result, roundTripMs) {
  // textContent sets plain text. It never runs text as HTML, so a review cannot inject code into the page.
  resultLabel.textContent = result.label === "positive" ? "Positive" : "Negative";
  // className replaces the element's classes; style.css colours .pill.positive green and .pill.negative red
  resultLabel.className = "pill " + result.label;
  resultProbability.textContent = asPercent(result.probability_positive);
  modelLatency.textContent = asMilliseconds(result.model_latency_ms);
  roundTripLatency.textContent = asMilliseconds(roundTripMs);
  resultThreshold.textContent = asPercent(result.threshold);

  // Show the body again with its animation: hide it, force the browser to notice (reading offsetWidth),
  // then show it. Without the middle step the animation would play only the first time.
  resultEmpty.hidden = true;
  resultBody.hidden = true;
  void resultBody.offsetWidth;
  resultBody.hidden = false;

  // Start the bar at 0, then grow it to the probability; the CSS transition animates the change.
  resultBar.className = "bar-fill " + result.label;
  resultBar.style.width = "0%";
  void resultBar.offsetWidth;
  resultBar.style.width = result.probability_positive * 100 + "%";
  // the threshold line sits at the threshold's position on the bar (0.467 -> 46.7 % from the left)
  thresholdMark.style.left = result.threshold * 100 + "%";
}

// --- The review, word by word --------------------------------------------------------------------------------

// Colours each word of the review by its push. Words the model never saw get a dashed border;
// punctuation and one-letter words are pale, because the vectorizer drops them.
function showReading(text, explanation, largestPush) {
  // a map from each listed single word to its push (pairs such as "so bad" are shown in the flow only)
  const pushOfWord = new Map();
  for (const term of explanation.terms) {
    if (!term.term.includes(" ")) pushOfWord.set(term.term, term.contribution);
  }
  const unknownWords = new Set(explanation.unknown_terms);

  reviewReading.replaceChildren();
  // split(/( ... )/u) cuts the text at every word of two or more letters or digits and keeps the words,
  // the same rule as the vectorizer's token pattern. The parts alternate: other text, word, other text, ...
  const parts = text.split(/([\p{L}\p{N}_]{2,})/u);
  parts.forEach((part, index) => {
    if (part === "") return;
    const span = document.createElement("span");
    span.textContent = part;
    if (index % 2 === 1) {
      // a word: odd positions of the split
      const word = part.toLowerCase();
      span.className = "word";
      // dataset.word: the lower-case word, so that a term of the flow can find its words later
      span.dataset.word = word;
      if (unknownWords.has(word)) {
        span.classList.add("unknown");
        span.title = "never seen in training: no push";
      } else if (pushOfWord.has(word)) {
        const push = pushOfWord.get(word);
        // the stronger the push, the stronger the colour (opacity between 0.12 and 0.62)
        const strength = 0.12 + 0.5 * Math.min(1, Math.abs(push) / largestPush);
        span.style.background = "rgba(" + (push >= 0 ? POSITIVE_RGB : NEGATIVE_RGB) + ", " + strength + ")";
        span.title = "push " + signed(push);
      }
    } else if (part.trim() !== "") {
      // punctuation or a one-letter word between the words
      span.className = "word ignored";
      span.title = "dropped by the vectorizer";
    }
    reviewReading.append(span);
  });
}

// Marks the words of one term in the review (for example "so" and "bad" for the pair "so bad").
function linkWords(term, isOn) {
  for (const word of term.split(" ")) {
    // querySelectorAll finds every element that matches; [data-word="..."] matches the data-word attribute
    for (const span of reviewReading.querySelectorAll('[data-word="' + CSS.escape(word) + '"]')) {
      span.classList.toggle("linked", isOn);
    }
  }
}

// --- The flow diagram ------------------------------------------------------------------------------------------

// Creates one SVG element with its attributes and adds it to a parent.
// SVG elements need their own namespace, so createElementNS instead of createElement.
function addSvg(parent, tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  parent.append(element);
  return element;
}

// Adds an SVG text element.
function addText(parent, content, attributes) {
  const element = addSvg(parent, "text", attributes);
  element.textContent = content;
  return element;
}

// Draws the flow: every term on the left sends an arrow, as wide as its push, into the sum (the log-odds);
// the sum goes through the sigmoid to the probability and the decision.
function showFlow(result, largestPush) {
  const explanation = result.explanation;

  // The rows on the left: the prior first, then the pushes to positive (largest first),
  // then the pushes to negative (largest first), then all further terms together.
  const positives = explanation.terms.filter((term) => term.contribution >= 0);
  const negatives = explanation.terms.filter((term) => term.contribution < 0);
  const rows = [
    { kind: "neutral", term: "prior", detail: "before reading any word", contribution: explanation.prior_log_odds },
    ...positives.map((term) => ({ kind: "positive", ...term })),
    ...negatives.map((term) => ({ kind: "negative", ...term })),
  ];
  if (explanation.other_terms_count > 0) {
    rows.push({
      kind: "neutral",
      term: explanation.other_terms_count + " further terms",
      detail: "their pushes added up",
      contribution: explanation.other_terms_contribution,
    });
  }

  // The geometry, in the units of the viewBox (the SVG scales to the width of the card)
  const width = 1160;
  const top = 44;                    // room for the column titles
  const rowHeight = 50;
  const chipWidth = 300;
  const chipHeight = 40;
  const height = Math.max(top + rows.length * rowHeight + 10, 300);
  const middle = top + (rows.length * rowHeight) / 2;   // the vertical centre of the rows
  const sumX = 640;                  // left edge of the sum node
  const sumWidth = 170;
  const sigmoidX = 900;              // centre of the sigmoid box
  const decisionX = 990;             // left edge of the decision node
  const decisionWidth = 170;

  flow.replaceChildren();
  const svg = addSvg(flow, "svg", { viewBox: "0 0 " + width + " " + height });

  // the column titles
  addText(svg, "Words and word pairs", { x: 0, y: 16, class: "flow-heading" });
  addText(svg, "Push = TF-IDF weight × log-likelihood ratio", { x: 470, y: 16, class: "flow-heading", "text-anchor": "middle" });
  addText(svg, "Sum", { x: sumX + sumWidth / 2, y: 16, class: "flow-heading", "text-anchor": "middle" });
  addText(svg, "Sigmoid", { x: sigmoidX, y: 16, class: "flow-heading", "text-anchor": "middle" });
  addText(svg, "Decision", { x: decisionX + decisionWidth / 2, y: 16, class: "flow-heading", "text-anchor": "middle" });

  // Each arrow is as wide as its push (between 2 and 28 units). The arrows meet at the sum, stacked
  // on top of each other, like the streams of a Sankey diagram.
  const arrowWidths = rows.map((row) => 2 + 26 * Math.min(1, Math.abs(row.contribution) / largestPush));
  const stackHeight = arrowWidths.reduce((total, arrowWidth) => total + arrowWidth + 3, 0);
  const sumHeight = Math.max(stackHeight + 48, 150);
  let stackY = middle - stackHeight / 2;

  // the group of all rows; hovering one row dims the others (see .flow-rows in style.css)
  const rowsGroup = addSvg(svg, "g", { class: "flow-rows" });

  rows.forEach((row, index) => {
    const rgb = row.kind === "positive" ? POSITIVE_RGB : row.kind === "negative" ? NEGATIVE_RGB : NEUTRAL_RGB;
    const color = "rgb(" + rgb + ")";
    const rowY = top + index * rowHeight + rowHeight / 2;    // the centre of this row
    const arrowWidth = arrowWidths[index];
    const endY = stackY + arrowWidth / 2;                     // where this arrow enters the sum
    stackY += arrowWidth + 3;

    const group = addSvg(rowsGroup, "g", { class: "flow-row" });

    // The arrow: a cubic Bézier curve "M start C control1, control2, end" that leaves the chip
    // horizontally and enters the sum horizontally.
    const startX = chipWidth;
    const path =
      "M " + startX + " " + rowY +
      " C " + (startX + 170) + " " + rowY + ", " + (sumX - 170) + " " + endY + ", " + sumX + " " + endY;
    // the pale band shows the size of the push; the moving dashes on top show its direction of travel
    addSvg(group, "path", { d: path, class: "flow-band", stroke: color, "stroke-width": arrowWidth });
    addSvg(group, "path", {
      d: path,
      class: "flow-stream",
      stroke: color,
      "stroke-width": Math.max(2, Math.min(arrowWidth * 0.45, 7)),
      // start each stream at a different moment, so they do not pulse together
      style: "animation-delay: -" + (index * 0.13).toFixed(2) + "s",
    });

    // the chip with the term, its push and, in small, the two numbers that make the push
    addSvg(group, "rect", {
      x: 0, y: rowY - chipHeight / 2, width: chipWidth, height: chipHeight,
      class: "flow-chip", fill: "rgba(" + rgb + ", 0.10)",
    });
    addText(group, row.term, { x: 14, y: rowY - 2, class: "flow-term" });
    const detail = row.detail || ("weight " + row.tfidf_weight.toFixed(2) + " × ratio " + signed(row.log_likelihood_ratio));
    addText(group, detail, { x: 14, y: rowY + 13, class: "flow-detail" });
    addText(group, signed(row.contribution), {
      x: chipWidth - 14, y: rowY + 5, class: "flow-value", "text-anchor": "end", fill: color,
    });

    // a tooltip, and the link to the words of the review
    // an SVG <title> inside a group is shown as a tooltip when the mouse rests on the group
    const tooltip = addSvg(group, "title", {});
    tooltip.textContent = row.term + ": push " + signed(row.contribution);
    if (row.kind !== "neutral") {
      group.addEventListener("mouseenter", () => linkWords(row.term, true));
      group.addEventListener("mouseleave", () => linkWords(row.term, false));
    }
  });

  // The sum node: the log-odds
  addSvg(svg, "rect", {
    x: sumX, y: middle - sumHeight / 2, width: sumWidth, height: sumHeight, class: "flow-node",
  });
  addText(svg, "log-odds", { x: sumX + sumWidth / 2, y: middle - 14, class: "flow-node-title", "text-anchor": "middle" });
  addText(svg, signed(explanation.log_odds), { x: sumX + sumWidth / 2, y: middle + 16, class: "flow-node-value", "text-anchor": "middle" });
  addText(svg, "prior + all pushes", { x: sumX + sumWidth / 2, y: middle + 36, class: "flow-node-note", "text-anchor": "middle" });

  // The sigmoid node: a square box with the S-shaped curve and a dot at this review's log-odds.
  // radius: half the side of the box
  const radius = 52;
  const linkPath1 = "M " + (sumX + sumWidth) + " " + middle + " L " + (sigmoidX - radius) + " " + middle;
  addSvg(svg, "path", { d: linkPath1, class: "flow-link" });
  addSvg(svg, "path", { d: linkPath1, class: "flow-link-stream" });
  addSvg(svg, "rect", {
    x: sigmoidX - radius, y: middle - radius, width: 2 * radius, height: 2 * radius, class: "flow-node",
  });
  // the curve: 60 points of sigmoid(z) for z from -6 to 6, drawn inside a 64 x 40 area of the box
  const curvePoints = [];
  for (let step = 0; step <= 60; step += 1) {
    const z = -6 + (12 * step) / 60;
    const x = sigmoidX - 32 + (64 * step) / 60;
    const y = middle + 20 - 40 / (1 + Math.exp(-z));
    curvePoints.push(x.toFixed(1) + "," + y.toFixed(1));
  }
  addSvg(svg, "polyline", { points: curvePoints.join(" "), fill: "none", stroke: "#c2c2c2", "stroke-width": 2 });
  const clampedZ = Math.max(-6, Math.min(6, explanation.log_odds));
  // a small square marker centred on the curve at this review's log-odds
  addSvg(svg, "rect", {
    x: sigmoidX - 32 + (64 * (clampedZ + 6)) / 12 - 4.5,
    y: middle + 20 - 40 / (1 + Math.exp(-clampedZ)) - 4.5,
    width: 9,
    height: 9,
    fill: result.label === "positive" ? "rgb(" + POSITIVE_RGB + ")" : "rgb(" + NEGATIVE_RGB + ")",
  });
  addText(svg, "σ(log-odds)", { x: sigmoidX, y: middle + radius + 20, class: "flow-node-note", "text-anchor": "middle" });

  // The decision node: the probability and the label
  const linkPath2 = "M " + (sigmoidX + radius) + " " + middle + " L " + decisionX + " " + middle;
  addSvg(svg, "path", { d: linkPath2, class: "flow-link" });
  addSvg(svg, "path", { d: linkPath2, class: "flow-link-stream" });
  addSvg(svg, "rect", { x: decisionX, y: middle - 75, width: decisionWidth, height: 150, class: "flow-node" });
  addText(svg, "probability", { x: decisionX + decisionWidth / 2, y: middle - 42, class: "flow-node-title", "text-anchor": "middle" });
  addText(svg, asPercent(result.probability_positive), {
    x: decisionX + decisionWidth / 2, y: middle - 10, class: "flow-node-value", "text-anchor": "middle",
  });
  const labelRgb = result.label === "positive" ? POSITIVE_RGB : NEGATIVE_RGB;
  addSvg(svg, "rect", {
    x: decisionX + decisionWidth / 2 - 50, y: middle + 6, width: 100, height: 28,
    fill: "rgba(" + labelRgb + ", 0.14)",
  });
  addText(svg, result.label === "positive" ? "Positive" : "Negative", {
    x: decisionX + decisionWidth / 2, y: middle + 25, "text-anchor": "middle",
    "font-size": 14, "font-weight": 700, fill: "rgb(" + labelRgb + ")",
  });
  const comparison = result.probability_positive >= result.threshold ? "≥" : "<";
  addText(svg, comparison + " threshold " + asPercent(result.threshold), {
    x: decisionX + decisionWidth / 2, y: middle + 56, class: "flow-node-note", "text-anchor": "middle",
  });

  // The same sum as one line of text
  const pushesTotal = explanation.log_odds - explanation.prior_log_odds;
  flowEquation.replaceChildren();
  const parts = [
    "prior ", ["b", signed(explanation.prior_log_odds)],
    "  +  pushes of the words ", ["b", signed(pushesTotal)],
    "  =  log-odds ", ["b", signed(explanation.log_odds)],
    "   →   σ(" + signed(explanation.log_odds) + ") = ", ["b", asPercent(result.probability_positive)],
    "   " + comparison + "   threshold " + asPercent(result.threshold) + "   →   ",
    ["b", result.label === "positive" ? "Positive" : "Negative"],
  ];
  for (const part of parts) {
    if (typeof part === "string") {
      flowEquation.append(part);
    } else {
      const bold = document.createElement(part[0]);
      bold.textContent = part[1];
      flowEquation.append(bold);
    }
  }
}

// Shows the whole explanation card for one result.
function showExplanation(text, result) {
  const explanation = result.explanation;
  // the largest push of this review sets the scale of the colours and arrow widths
  const largestPush = Math.max(
    0.05,
    ...explanation.terms.map((term) => Math.abs(term.contribution)),
    Math.abs(explanation.other_terms_contribution),
  );
  showReading(text, explanation, largestPush);
  showFlow(result, largestPush);
  explainCard.hidden = true;
  void explainCard.offsetWidth;
  explainCard.hidden = false;
}

// --- History ---------------------------------------------------------------------------------------------------

// Draws the history list again from the array `history`. A click on an entry shows it again.
function showHistory() {
  // replaceChildren() with no arguments removes all items; then we add them again, newest first
  historyList.replaceChildren();
  for (const entry of history) {
    // createElement("li") makes a new list item; the elements inside hold the label, the text and the figures
    const item = document.createElement("li");
    item.title = "Show this result again";
    item.style.cursor = "pointer";

    const pill = document.createElement("span");
    pill.className = "pill " + entry.result.label;
    pill.textContent = entry.result.label === "positive" ? "Positive" : "Negative";

    const text = document.createElement("span");
    text.className = "history-text";
    text.textContent = entry.text;

    // the probability in bold, then the two latencies
    const figures = document.createElement("span");
    figures.className = "history-figures";
    const probability = document.createElement("strong");
    probability.textContent = asPercent(entry.result.probability_positive);
    figures.append(
      probability,
      " · model " + asMilliseconds(entry.result.model_latency_ms) + " · round trip " + asMilliseconds(entry.roundTripMs),
    );

    // a click puts the text back into the box and shows its result and explanation again, without a new request
    item.addEventListener("click", () => {
      reviewInput.value = entry.text;
      updateCharacterCount();
      showResult(entry.result, entry.roundTripMs);
      showExplanation(entry.text, entry.result);
    });

    // append(...) puts the parts into the list item, and the item into the list
    item.append(pill, text, figures);
    historyList.append(item);
  }
}

// --- Input ---------------------------------------------------------------------------------------------------------

// Updates "123 / 5,000 characters" while the user types; red when fewer than 200 characters are left.
function updateCharacterCount() {
  const used = reviewInput.value.length;
  // toLocaleString("en-US") writes 5000 as "5,000"
  characterCount.textContent =
    used.toLocaleString("en-US") + " / " + MAX_REVIEW_CHARACTERS.toLocaleString("en-US") + " characters";
  characterCount.classList.toggle("near-limit", MAX_REVIEW_CHARACTERS - used < 200);
}

// What happens when the user asks for a prediction.
async function onPredict() {
  // trim() removes spaces at both ends, so a text of only spaces counts as empty
  const text = reviewInput.value.trim();
  if (text === "") {
    errorMessage.textContent = "Please type a review first.";
    return;
  }
  errorMessage.textContent = "";
  // disable the button while the request runs, so it cannot be sent twice
  predictButton.disabled = true;
  predictButton.textContent = "Predicting…";

  // try { ... } catch (error) { ... } finally { ... }: if anything in "try" fails, run "catch";
  // run "finally" in both cases
  try {
    // { result, roundTripMs } = ...: take the two properties of the returned object as two names
    const { result, roundTripMs } = await requestPrediction(text);
    showResult(result, roundTripMs);
    showExplanation(text, result);
    // unshift adds the new entry at the start of the array, so the newest is shown first
    history.unshift({ text: text, result: result, roundTripMs: roundTripMs });
    showHistory();
  } catch (error) {
    errorMessage.textContent = "Could not get a prediction. Is the back end running? (" + error.message + ")";
    // ask the health endpoint again, so the dot in the top bar shows the current state
    checkApi();
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Predict";
  }
}

// addEventListener(type, listener): run the listener function whenever the event happens.
predictButton.addEventListener("click", onPredict);
// "input": the text changed (typing, pasting, deleting)
reviewInput.addEventListener("input", updateCharacterCount);

// Keyboard shortcut: Command + Enter (Mac) or Ctrl + Enter (Windows, Linux) in the text box also predicts.
reviewInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
    // preventDefault() stops the default action, here a new line in the text box
    event.preventDefault();
    onPredict();
  }
});

// The example buttons: a click puts the example's text (its data-text attribute) into the box and predicts.
// querySelectorAll(".chip") finds every element with class="chip"; dataset.text reads data-text.
for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    reviewInput.value = chip.dataset.text;
    updateCharacterCount();
    onPredict();
  });
}

// When the page opens: ask whether the API is up, and show the empty counter.
checkApi();
updateCharacterCount();
