/*
  frontend/app.js: what the page does. It sends the request to the back end, shows the predicted intent,
  draws the attention weights of the chosen layer and head as lines and as a table of numbers, draws all 72
  tables as small squares, and draws how much each word matters for the decision. It also keeps a history,
  counts characters and shows whether the API is up.
  Where it fits: index.html loads this file. Each request goes to /api/... on the same address as the page;
  nginx (frontend/nginx.conf) passes it on to the back end without the /api prefix (/api/predict -> /predict).
  The history lives only in the variable `history` below: refreshing the page clears it.

  JavaScript has no named arguments like Python. Where a function takes several settings, they are passed
  as one object with named properties, for example fetch(url, { method: "POST", ... }).
*/

"use strict";

// The longest request the API accepts, the same number as MAX_REQUEST_CHARACTERS in the back end's config.py
const MAX_REQUEST_CHARACTERS = 300;
// DistilBERT's shape: 6 layers, 12 attention heads in each
const N_LAYERS = 6;
const N_HEADS = 12;
// The value of the head control that means "the average of the 12 heads"
const AVERAGE = "average";
// How long Play shows each layer, in milliseconds
const PLAY_STEP_MS = 1500;

// The colours as red-green-blue numbers, so that we can add an opacity to them
const POSITIVE_RGB = "30, 158, 60";    // the word supports the predicted intent
const NEGATIVE_RGB = "228, 0, 43";     // the word works against it; also the chosen token
const NEUTRAL_RGB = "107, 107, 107";

// The elements of index.html that this file fills in or listens to
const requestInput = document.getElementById("request-input");
const characterCount = document.getElementById("character-count");
const predictButton = document.getElementById("predict-button");
const errorMessage = document.getElementById("error-message");
const apiStatus = document.getElementById("api-status");
const apiStatusText = document.getElementById("api-status-text");
const resultEmpty = document.getElementById("result-empty");
const resultBody = document.getElementById("result-body");
const resultIntent = document.getElementById("result-intent");
const resultProbability = document.getElementById("result-probability");
const topIntents = document.getElementById("top-intents");
const modelLatency = document.getElementById("model-latency");
const roundTripLatency = document.getElementById("round-trip-latency");
const tokenCount = document.getElementById("token-count");
const attentionCard = document.getElementById("attention-card");
const layerButtons = document.getElementById("layer-buttons");
const headButtons = document.getElementById("head-buttons");
const playButton = document.getElementById("play-button");
const headSummary = document.getElementById("head-summary");
const attentionLines = document.getElementById("attention-lines");
const attentionMatrix = document.getElementById("attention-matrix");
const focusSentence = document.getElementById("focus-sentence");
const headGrid = document.getElementById("head-grid");
const decisionCard = document.getElementById("decision-card");
const tokenReading = document.getElementById("token-reading");
const flow = document.getElementById("flow");
const flowEquation = document.getElementById("flow-equation");
const historyList = document.getElementById("history-list");

// What the page shows right now. `shown` is the result on screen; layer and head say which attention table;
// chosenToken is the position of the token whose attention is drawn in red; playTimer runs while Play is on.
const view = { shown: null, layer: 0, head: AVERAGE, chosenToken: 1, playTimer: null };
// The history of this visit, newest first. It exists only in memory.
const history = [];

// --- Small helpers for text ---------------------------------------------------------------------------------

// 0.981 -> "98.1 %"
function asPercent(probability) {
  return (probability * 100).toFixed(1) + " %";
}
// 0.2814 -> "28 %": attention weights are read best as whole percentages
function asWholePercent(weight) {
  return Math.round(weight * 100) + " %";
}
// 12.61 -> "12.6 ms"
function asMilliseconds(milliseconds) {
  return (milliseconds < 10 ? milliseconds.toFixed(2) : milliseconds.toFixed(1)) + " ms";
}
// a change of probability in percentage points (pp): -0.871 -> "−87.1 pp" (a real minus sign)
function asPoints(change) {
  return (change >= 0 ? "+" : "−") + Math.abs(change * 100).toFixed(1) + " pp";
}
// [CLS] and [SEP] are the special tokens the tokenizer adds; they belong to no typed word
function isSpecial(token) {
  return token.word_index === null;
}

// --- Talking to the back end ------------------------------------------------------------------------------

async function checkApi() {
  try {
    const response = await fetch("/api/health");
    apiStatus.classList.toggle("online", response.ok);
    apiStatus.classList.toggle("offline", !response.ok);
    apiStatusText.textContent = response.ok ? "API online" : "API not ready";
  } catch (error) {
    apiStatus.classList.remove("online");
    apiStatus.classList.add("offline");
    apiStatusText.textContent = "API offline";
  }
}

// Sends one request to the back end; returns its answer and the round-trip time in milliseconds
async function requestPrediction(text) {
  const started = performance.now();
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: text }),
  });
  if (!response.ok) {
    throw new Error("The back end answered with status " + response.status + ".");
  }
  const result = await response.json();
  return { result: result, roundTripMs: performance.now() - started };
}

// --- SVG helpers ----------------------------------------------------------------------------------------------

// Creates one SVG element with its attributes and adds it to a parent (SVG needs createElementNS)
function addSvg(parent, tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  parent.append(element);
  return element;
}
function addText(parent, content, attributes) {
  const element = addSvg(parent, "text", attributes);
  element.textContent = content;
  return element;
}

// --- The result card --------------------------------------------------------------------------------------

function showResult(result, roundTripMs) {
  resultIntent.textContent = result.intent;
  resultProbability.textContent = asPercent(result.probability);
  modelLatency.textContent = asMilliseconds(result.model_latency_ms);
  roundTripLatency.textContent = asMilliseconds(roundTripMs);
  tokenCount.textContent = result.tokens.length + (result.is_truncated ? " (cut)" : "");

  // the 5 most probable intents: name, bar, percentage
  topIntents.replaceChildren();
  for (const entry of result.top_intents) {
    const item = document.createElement("li");
    const name = document.createElement("span");
    name.className = "intent-name";
    name.textContent = entry.intent;
    const track = document.createElement("span");
    track.className = "intent-bar-track";
    const bar = document.createElement("span");
    bar.className = "intent-bar";
    bar.style.display = "block";
    track.append(bar);
    const percent = document.createElement("span");
    percent.className = "intent-percent";
    percent.textContent = asPercent(entry.probability);
    item.append(name, track, percent);
    topIntents.append(item);
    // grow the bar from 0 after the browser has drawn it, so the CSS transition animates it
    requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = entry.probability * 100 + "%"; }));
  }

  resultEmpty.hidden = true;
  resultBody.hidden = true;
  void resultBody.offsetWidth;   // reading offsetWidth makes the browser notice, so the fade-in plays again
  resultBody.hidden = false;
}

// --- Part 1: the attention table of one layer and head -------------------------------------------------------

// The table for the chosen layer and head: rows = the token that looks, columns = the token it looks at.
// For AVERAGE, the mean of the 12 heads (still a table whose rows add up to 1).
function attentionTable(result, layer, head) {
  if (head !== AVERAGE) return result.attention[layer][head];
  const n = result.tokens.length;
  const table = [];
  for (let row = 0; row < n; row += 1) {
    table.push(new Array(n).fill(0));
    for (let headIndex = 0; headIndex < N_HEADS; headIndex += 1) {
      for (let column = 0; column < n; column += 1) {
        table[row][column] += result.attention[layer][headIndex][row][column] / N_HEADS;
      }
    }
  }
  return table;
}

// Where the attention of the word tokens goes, averaged over them, split into five kinds that add up to 100 %.
// The patterns that Clark et al. (2019) found in many BERT heads: to [CLS]/[SEP], to the previous or the next token.
function summarise(result, table) {
  const tokens = result.tokens;
  const wordRows = tokens.map((token, index) => index).filter((index) => !isSpecial(tokens[index]));
  const rows = wordRows.length > 0 ? wordRows : tokens.map((token, index) => index);
  const shares = { special: 0, self: 0, previous: 0, next: 0, other: 0 };
  for (const row of rows) {
    table[row].forEach((weight, column) => {
      // each column counts in exactly one kind, the first that applies, so the five kinds add up to 100 %
      let kind = "other";
      if (isSpecial(tokens[column])) kind = "special";
      else if (column === row) kind = "self";
      else if (column === row - 1) kind = "previous";
      else if (column === row + 1) kind = "next";
      shares[kind] += weight / rows.length;
    });
  }
  return shares;
}

function showHeadSummary(result, table) {
  const shares = summarise(result, table);
  const names = {
    special: "to [CLS] and [SEP]",
    self: "to itself",
    previous: "to the previous token",
    next: "to the next token",
    other: "to all other tokens",
  };
  const largest = Object.keys(shares).reduce((best, kind) => (shares[kind] > shares[best] ? kind : best));
  headSummary.replaceChildren();
  const title = document.createElement("div");
  title.className = "summary-title";
  const headName = view.head === AVERAGE ? "all heads" : "head " + (view.head + 1);
  title.innerHTML = "<b>Layer " + (view.layer + 1) + " · " + headName + "</b><br>where the words' attention goes";
  headSummary.append(title);
  for (const kind of Object.keys(names)) {
    const box = document.createElement("div");
    box.className = "share" + (kind === largest ? " largest" : "");
    const value = document.createElement("span");
    value.className = "share-value";
    value.textContent = asWholePercent(shares[kind]);
    const name = document.createElement("span");
    name.className = "share-name";
    name.textContent = names[kind];
    box.append(value, name);
    headSummary.append(box);
  }
}

// The lines view. Built once per result (buildLines) and updated for every layer, head or token (updateLines),
// so that the browser can animate the change of the curves' widths.
const lines = { curves: [], leftTokens: [], leftBoxes: [], percents: [] };

function buildLines(result) {
  const tokens = result.tokens;
  const n = tokens.length;
  const width = 560;
  const top = 34;
  const rowHeight = n <= 12 ? 42 : n <= 24 ? 30 : 20;   // short requests get taller rows
  const leftX = 128;      // right edge of the left tokens
  const rightX = 400;     // left edge of the right tokens
  const height = top + n * rowHeight;
  attentionLines.replaceChildren();
  const svg = addSvg(attentionLines, "svg", { viewBox: "0 0 " + width + " " + height });
  addText(svg, "the token that looks", { x: leftX, y: 14, class: "side-label", "text-anchor": "end" });
  addText(svg, "the tokens it looks at", { x: rightX, y: 14, class: "side-label" });

  const curvesGroup = addSvg(svg, "g", {});
  lines.curves = [];
  lines.leftTokens = [];
  lines.leftBoxes = [];
  lines.percents = [];
  const rowY = (index) => top + index * rowHeight + rowHeight / 2;

  // one curve for every pair (from, to): a cubic Bézier that leaves and enters horizontally
  for (let from = 0; from < n; from += 1) {
    lines.curves.push([]);
    for (let to = 0; to < n; to += 1) {
      const path =
        "M " + (leftX + 8) + " " + rowY(from) +
        " C " + (leftX + 140) + " " + rowY(from) + ", " + (rightX - 140) + " " + rowY(to) + ", " + (rightX - 8) + " " + rowY(to);
      lines.curves[from].push(addSvg(curvesGroup, "path", { d: path, class: "attention-curve" }));
    }
  }

  tokens.forEach((token, index) => {
    const special = isSpecial(token) ? " special" : "";
    // the left token: a transparent box behind it makes the whole row easy to hover and click
    const box = addSvg(svg, "rect", { x: 0, y: rowY(index) - rowHeight / 2, width: leftX + 6, height: rowHeight, class: "line-token-box" });
    const left = addText(svg, token.token, { x: leftX, y: rowY(index) + 5, class: "line-token" + special, "text-anchor": "end" });
    addText(svg, token.token, { x: rightX, y: rowY(index) + 5, class: "line-token" + special });
    const percent = addText(svg, "", { x: width - 2, y: rowY(index) + 5, class: "line-percent", "text-anchor": "end" });
    lines.leftTokens.push(left);
    lines.leftBoxes.push(box);
    lines.percents.push(percent);
    // hovering shows a token's attention; a click keeps it chosen after the mouse leaves
    for (const target of [box, left]) {
      target.addEventListener("mouseenter", () => drawAttention(index));
      target.addEventListener("mouseleave", () => drawAttention(view.chosenToken));
      target.addEventListener("click", () => { view.chosenToken = index; drawAttention(index); });
    }
  });
}

function updateLines(table, focusToken) {
  const n = table.length;
  for (let from = 0; from < n; from += 1) {
    for (let to = 0; to < n; to += 1) {
      const weight = table[from][to];
      const curve = lines.curves[from][to];
      if (from === focusToken) {
        // the chosen token: red, as wide as its weight (up to 16 units), clearly visible
        curve.style.stroke = "rgb(" + NEGATIVE_RGB + ")";
        curve.style.strokeWidth = (0.5 + 16 * weight).toFixed(2);
        curve.style.strokeOpacity = (0.25 + 0.75 * Math.min(1, weight * 2)).toFixed(2);
      } else {
        // all other tokens: thin grey lines, so the whole pattern stays visible in the background
        curve.style.stroke = "#8a8a8a";
        curve.style.strokeWidth = (0.3 + 4 * weight).toFixed(2);
        curve.style.strokeOpacity = (0.5 * weight).toFixed(3);
      }
    }
  }
  // the chosen curves are drawn last, on top of the grey ones
  for (const curve of lines.curves[focusToken]) curve.parentNode.append(curve);
  lines.leftTokens.forEach((element, index) => element.classList.toggle("chosen", index === focusToken));
  lines.leftBoxes.forEach((element, index) => element.classList.toggle("chosen", index === focusToken));
  lines.percents.forEach((element, index) => { element.textContent = asWholePercent(table[focusToken][index]); });
}

// The matrix view: one square per pair, darker for more attention, with its percentage when there is room
const matrix = { cells: [], texts: [], rowTokens: [], outline: null, cellSize: 0, top: 0 };

function buildMatrix(result) {
  const tokens = result.tokens;
  const n = tokens.length;
  const labelWidth = 110;
  const top = 92;                                   // room for the slanted column labels
  const cellSize = Math.min(46, 560 / n);
  const width = labelWidth + n * cellSize + 30;
  const height = top + n * cellSize + 4;
  const isNumbered = n <= 16;                       // write the percentages only when the squares are large enough
  // long requests: smaller labels, and only every labelStep-th token labelled (the tooltips name every square)
  const labelSize = Math.min(13, Math.max(9, cellSize * 0.8));
  const labelStep = Math.ceil(labelSize * 1.1 / cellSize);
  attentionMatrix.replaceChildren();
  const svg = addSvg(attentionMatrix, "svg", { viewBox: "0 0 " + width + " " + height });
  matrix.cells = [];
  matrix.texts = [];
  matrix.rowTokens = [];
  matrix.cellSize = cellSize;
  matrix.top = top;

  tokens.forEach((token, column) => {
    // a column label, slanted by -50 degrees so that long tokens fit
    const x = labelWidth + column * cellSize + cellSize / 2;
    if (column % labelStep !== 0 && column !== n - 1) return;
    addText(svg, token.token, {
      x: 0, y: 0, class: "matrix-token" + (isSpecial(token) ? " special" : ""), style: "font-size: " + labelSize + "px",
      transform: "translate(" + (x + 4) + " " + (top - 8) + ") rotate(-50)",
    });
  });
  tokens.forEach((token, row) => {
    const y = top + row * cellSize;
    const isLabelled = row % labelStep === 0 || row === n - 1;
    matrix.rowTokens.push(addText(svg, isLabelled ? token.token : "", {
      x: labelWidth - 10, y: y + cellSize / 2 + labelSize * 0.35, class: "matrix-token" + (isSpecial(token) ? " special" : ""),
      "text-anchor": "end", style: "font-size: " + labelSize + "px",
    }));
    matrix.cells.push([]);
    matrix.texts.push([]);
    for (let column = 0; column < n; column += 1) {
      const cell = addSvg(svg, "rect", {
        x: labelWidth + column * cellSize, y: y, width: cellSize - 1, height: cellSize - 1, class: "cell", fill: "#000000",
      });
      const tooltip = addSvg(cell, "title", {});
      cell.addEventListener("mouseenter", () => drawAttention(row));
      cell.addEventListener("mouseleave", () => drawAttention(view.chosenToken));
      cell.addEventListener("click", () => { view.chosenToken = row; drawAttention(row); });
      matrix.cells[row].push({ cell: cell, tooltip: tooltip });
      matrix.texts[row].push(isNumbered ? addText(svg, "", {
        x: labelWidth + column * cellSize + cellSize / 2, y: y + cellSize / 2 + 4, class: "cell-text", "text-anchor": "middle",
      }) : null);
    }
  });
  // the red outline around the chosen row
  matrix.outline = addSvg(svg, "rect", { x: labelWidth - 2, y: top, width: n * cellSize + 3, height: cellSize + 1, class: "row-outline" });
}

function updateMatrix(result, table, focusToken) {
  const tokens = result.tokens;
  table.forEach((rowWeights, row) => {
    rowWeights.forEach((weight, column) => {
      const { cell, tooltip } = matrix.cells[row][column];
      // the square's darkness is the weight itself: 0 % white, 100 % black
      cell.style.fillOpacity = weight.toFixed(3);
      tooltip.textContent = tokens[row].token + " → " + tokens[column].token + ": " + (weight * 100).toFixed(1) + " %";
      const text = matrix.texts[row][column];
      if (text) {
        text.textContent = Math.round(weight * 100);
        text.setAttribute("fill", weight > 0.45 ? "#ffffff" : "#555555");
      }
    });
  });
  matrix.rowTokens.forEach((element, index) => element.classList.toggle("chosen", index === focusToken));
  matrix.outline.setAttribute("y", matrix.top + focusToken * matrix.cellSize - 1);
}

// One sentence about the token under focus: its three largest weights
function showFocusSentence(result, table, focusToken) {
  const tokens = result.tokens;
  const ranked = table[focusToken]
    .map((weight, column) => ({ weight: weight, column: column }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 3);
  focusSentence.replaceChildren();
  const tokenSpan = (text) => {
    const span = document.createElement("span");
    span.className = "tok";
    span.textContent = text;
    return span;
  };
  const where = view.head === AVERAGE ? "layer " + (view.layer + 1) + " (average of the heads)" : "layer " + (view.layer + 1) + ", head " + (view.head + 1);
  focusSentence.append("In " + where + ", ", tokenSpan(tokens[focusToken].token), " gives its largest weights to ");
  ranked.forEach((entry, place) => {
    focusSentence.append(tokenSpan(tokens[entry.column].token), " " + asWholePercent(entry.weight));
    focusSentence.append(place < ranked.length - 2 ? ", " : place === ranked.length - 2 ? " and " : ".");
  });
}

// Redraws everything that depends on the layer, the head and the token under focus
function drawAttention(focusToken) {
  const result = view.shown.result;
  const table = attentionTable(result, view.layer, view.head);
  showHeadSummary(result, table);
  updateLines(table, focusToken);
  updateMatrix(result, table, focusToken);
  showFocusSentence(result, table, focusToken);
  markChosenButtons();
}

// --- The controls: layer, head, Play -------------------------------------------------------------------------

function buildControls() {
  for (let layer = 0; layer < N_LAYERS; layer += 1) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = layer + 1;
    button.dataset.layer = layer;
    button.addEventListener("click", () => { stopPlay(); chooseTable(layer, view.head); });
    layerButtons.append(button);
  }
  const headValues = [AVERAGE, ...Array.from({ length: N_HEADS }, (unused, head) => head)];
  for (const head of headValues) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = head === AVERAGE ? "average" : head + 1;
    button.dataset.head = head;
    button.addEventListener("click", () => chooseTable(view.layer, head));
    headButtons.append(button);
  }
  playButton.addEventListener("click", () => (view.playTimer ? stopPlay() : startPlay()));
}

function chooseTable(layer, head) {
  view.layer = layer;
  view.head = head;
  if (view.shown) drawAttention(view.chosenToken);
}

// aria-pressed="true" marks the chosen buttons (style.css draws them black; screen readers read them as pressed)
function markChosenButtons() {
  for (const button of layerButtons.children) button.setAttribute("aria-pressed", String(Number(button.dataset.layer) === view.layer));
  for (const button of headButtons.children) {
    const head = button.dataset.head === AVERAGE ? AVERAGE : Number(button.dataset.head);
    button.setAttribute("aria-pressed", String(head === view.head));
  }
  for (const thumb of headGrid.querySelectorAll(".thumb")) {
    const head = thumb.dataset.head === AVERAGE ? AVERAGE : Number(thumb.dataset.head);
    thumb.setAttribute("aria-pressed", String(Number(thumb.dataset.layer) === view.layer && head === view.head));
  }
}

// Play: show layer 1, then 2, ..., then 6, one every PLAY_STEP_MS, with the chosen head
function startPlay() {
  playButton.setAttribute("aria-pressed", "true");
  playButton.textContent = "■ Stop";
  chooseTable(0, view.head);
  view.playTimer = setInterval(() => {
    if (view.layer === N_LAYERS - 1) return stopPlay();
    chooseTable(view.layer + 1, view.head);
  }, PLAY_STEP_MS);
}
function stopPlay() {
  clearInterval(view.playTimer);
  view.playTimer = null;
  playButton.setAttribute("aria-pressed", "false");
  playButton.textContent = "▶ Play the layers";
}

// --- All 72 tables at a glance ---------------------------------------------------------------------------------

function buildHeadGrid(result) {
  const n = result.tokens.length;
  headGrid.replaceChildren();
  // the header row: an empty corner, "avg", then the head numbers
  const corner = document.createElement("span");
  headGrid.append(corner);
  for (const label of ["avg", ...Array.from({ length: N_HEADS }, (unused, head) => "head " + (head + 1))]) {
    const span = document.createElement("span");
    span.className = "grid-label";
    span.textContent = label;
    headGrid.append(span);
  }
  for (let layer = 0; layer < N_LAYERS; layer += 1) {
    const label = document.createElement("span");
    label.className = "grid-label layer";
    label.textContent = "layer " + (layer + 1);
    headGrid.append(label);
    for (const head of [AVERAGE, ...Array.from({ length: N_HEADS }, (unused, index) => index)]) {
      const table = attentionTable(result, layer, head);
      // a canvas of n × n pixels, one pixel per pair; CSS scales it up with sharp squares (image-rendering: pixelated)
      // a button holds the drawing, so that the keyboard can reach it (Tab) and choose it (Enter)
      const thumb = document.createElement("button");
      thumb.type = "button";
      thumb.className = "thumb";
      thumb.dataset.layer = layer;
      thumb.dataset.head = head;
      const canvas = document.createElement("canvas");
      canvas.width = n;
      canvas.height = n;
      thumb.append(canvas);
      const shares = summarise(result, table);
      thumb.title = "layer " + (layer + 1) + ", " + (head === AVERAGE ? "average of the heads" : "head " + (head + 1)) +
        ": " + asWholePercent(shares.special) + " to [CLS]/[SEP], " + asWholePercent(shares.previous) + " to the previous token, " +
        asWholePercent(shares.next) + " to the next token";
      const context = canvas.getContext("2d");
      table.forEach((rowWeights, row) => rowWeights.forEach((weight, column) => {
        context.fillStyle = "rgba(0, 0, 0, " + weight.toFixed(3) + ")";
        context.fillRect(column, row, 1, 1);
      }));
      thumb.setAttribute("aria-label", thumb.title);
      thumb.addEventListener("click", () => {
        stopPlay();
        chooseTable(layer, head);
        // bring the large views into sight after a click in the grid
        attentionLines.scrollIntoView({ behavior: "smooth", block: "center" });
      });
      headGrid.append(thumb);
    }
  }
}

// --- Part 2: how the words reach the decision -------------------------------------------------------------

// The colour of a word's effect: green when the probability drops without it (it supported the intent),
// red when it rises (it worked against it); the strength grows with the size of the change
function effectColour(change, largestChange, minimum) {
  const strength = minimum + (0.62 - minimum) * Math.min(1, Math.abs(change) / largestChange);
  return "rgba(" + (change <= 0 ? POSITIVE_RGB : NEGATIVE_RGB) + ", " + strength.toFixed(2) + ")";
}

function showTokenReading(result, largestChange) {
  const changeOfWord = new Map(result.words.map((word) => [word.word_index, word.change]));
  tokenReading.replaceChildren();
  for (const token of result.tokens) {
    const span = document.createElement("span");
    span.textContent = token.token;
    span.className = "token";
    if (isSpecial(token)) {
      span.classList.add("special");
      span.title = token.token === "[CLS]" ? "added by the tokenizer; its last vector goes to the classification head"
                                            : "added by the tokenizer at the end";
    } else {
      span.dataset.word = token.word_index;
      if (token.token.startsWith("##")) span.classList.add("piece");
      const change = changeOfWord.get(token.word_index);
      span.style.background = effectColour(change, largestChange, 0.06);
      span.title = "without its word: " + asPoints(change);
    }
    tokenReading.append(span);
  }
  if (result.is_truncated) {
    const note = document.createElement("span");
    note.className = "cut-note";
    note.textContent = "cut here: the model reads at most 64 tokens, so the rest of the request was not read";
    tokenReading.append(note);
  }
}

// Marks the tokens of one word in the reading above the flow
function linkTokens(wordIndex, isOn) {
  for (const span of tokenReading.querySelectorAll('[data-word="' + wordIndex + '"]')) span.classList.toggle("linked", isOn);
}

// The share of [CLS]'s attention that goes to each word in the last layer, averaged over the heads
// (the tokens of a word added up); shown next to each word to compare it with the measured effect
function lastLayerClsShare(result) {
  const table = attentionTable(result, N_LAYERS - 1, AVERAGE);
  const share = new Map();
  result.tokens.forEach((token, column) => {
    if (!isSpecial(token)) share.set(token.word_index, (share.get(token.word_index) || 0) + table[0][column]);
  });
  return share;
}

function showFlow(result, largestChange) {
  const words = result.words;
  const clsShare = lastLayerClsShare(result);
  // the geometry, in the units of the viewBox (the SVG scales to the width of the card)
  const width = 1160;
  const top = 44;
  const rowHeight = 66;
  const chipWidth = 350;
  const chipHeight = 56;
  const encoderX = 560;
  const encoderWidth = 160;
  const headX = 820;
  const headWidth = 150;
  const decisionX = 1000;
  const decisionWidth = 160;

  flow.replaceChildren();
  // the viewBox is set below, once the height is known
  const svg = addSvg(flow, "svg", {});
  addText(svg, "Words, in the order typed (click one to open its attention)", { x: 0, y: 16, class: "flow-heading" });
  addText(svg, "Encoder", { x: encoderX + encoderWidth / 2, y: 16, class: "flow-heading", "text-anchor": "middle" });
  addText(svg, "Head", { x: headX + headWidth / 2, y: 16, class: "flow-heading", "text-anchor": "middle" });
  addText(svg, "Decision", { x: decisionX + decisionWidth / 2, y: 16, class: "flow-heading", "text-anchor": "middle" });

  // each band is as wide as the change without its word (2 to 28 units); the bands meet at the encoder, stacked
  const bandWidths = words.map((word) => 2 + 26 * Math.min(1, Math.abs(word.change) / largestChange));
  const stackHeight = bandWidths.reduce((total, bandWidth) => total + bandWidth + 3, 0);
  const encoderHeight = Math.max(stackHeight + 70, 200);
  // the vertical centre: the middle of the word rows, but low enough that the encoder box clears the headings
  const middle = Math.max(top + (words.length * rowHeight) / 2, top + encoderHeight / 2 + 6);
  const height = Math.max(top + words.length * rowHeight + 10, middle + encoderHeight / 2 + 10);
  svg.setAttribute("viewBox", "0 0 " + width + " " + height);
  let stackY = middle - stackHeight / 2;
  const rowsGroup = addSvg(svg, "g", { class: "flow-rows" });

  words.forEach((word, index) => {
    const rgb = Math.abs(word.change) < 0.005 ? NEUTRAL_RGB : word.change <= 0 ? POSITIVE_RGB : NEGATIVE_RGB;
    const colour = "rgb(" + rgb + ")";
    const rowY = top + index * rowHeight + rowHeight / 2;
    const chipTop = rowY - chipHeight / 2;
    const bandWidth = bandWidths[index];
    const endY = stackY + bandWidth / 2;
    stackY += bandWidth + 3;
    const group = addSvg(rowsGroup, "g", { class: "flow-row clickable" });

    const path = "M " + chipWidth + " " + rowY + " C " + (chipWidth + 110) + " " + rowY + ", " + (encoderX - 110) + " " + endY + ", " + encoderX + " " + endY;
    addSvg(group, "path", { d: path, class: "flow-band", stroke: colour, "stroke-width": bandWidth });
    addSvg(group, "path", {
      d: path, class: "flow-stream", stroke: colour, "stroke-width": Math.max(2, Math.min(bandWidth * 0.45, 7)),
      style: "animation-delay: -" + (index * 0.13).toFixed(2) + "s",
    });

    // the chip: line 1 the word and its change; line 2 the probability without it; line 3 a grey bar for comparison
    addSvg(group, "rect", { x: 0, y: chipTop, width: chipWidth, height: chipHeight, class: "flow-chip", fill: "rgba(" + rgb + ", 0.10)" });
    addText(group, word.word, { x: 14, y: chipTop + 19, class: "flow-term" });
    addText(group, asPoints(word.change), { x: chipWidth - 14, y: chipTop + 19, class: "flow-value", "text-anchor": "end", fill: colour });
    const changed = word.top_intent_without !== result.intent ? "  ·  then " + word.top_intent_without : "";
    addText(group, "without it: " + asPercent(result.probability) + " → " + asPercent(word.probability_without) + changed,
      { x: 14, y: chipTop + 35, class: "flow-detail" });
    // the grey bar: how much [CLS] looks at this word in layer 6 (average of the heads), 0 to 100 % over 120 units
    const share = clsShare.get(word.word_index) || 0;
    addSvg(group, "rect", { x: 14, y: chipTop + 42, width: 120, height: 6, fill: "#e2e2e2" });
    addSvg(group, "rect", { x: 14, y: chipTop + 42, width: 120 * share, height: 6, fill: "#8a8a8a" });
    addText(group, "[CLS] looks at it: " + asWholePercent(share) + " (layer 6)", { x: 142, y: chipTop + 49, class: "flow-detail" });

    const tooltip = addSvg(group, "title", {});
    tooltip.textContent = "Click to open the attention of " + word.word;
    group.addEventListener("mouseenter", () => linkTokens(word.word_index, true));
    group.addEventListener("mouseleave", () => linkTokens(word.word_index, false));
    group.addEventListener("click", () => openWordAttention(result, word.word_index));
  });

  // the encoder: what it is, in three short lines
  const encoderTop = middle - encoderHeight / 2;
  const encoderCentre = encoderX + encoderWidth / 2;
  addSvg(svg, "rect", { x: encoderX, y: encoderTop, width: encoderWidth, height: encoderHeight, class: "flow-node" });
  addText(svg, "DistilBERT", { x: encoderCentre, y: middle - 30, class: "flow-node-title", "text-anchor": "middle" });
  addText(svg, "6 layers", { x: encoderCentre, y: middle - 2, class: "flow-node-big", "text-anchor": "middle" });
  addText(svg, "× 12 heads", { x: encoderCentre, y: middle + 20, class: "flow-node-note", "text-anchor": "middle" });
  addText(svg, "every token reads", { x: encoderCentre, y: middle + 46, class: "flow-node-note", "text-anchor": "middle" });
  addText(svg, "every token", { x: encoderCentre, y: middle + 61, class: "flow-node-note", "text-anchor": "middle" });

  // the link to the head: only the [CLS] vector goes on; its label sits above the line, between the boxes
  const link1 = "M " + (encoderX + encoderWidth) + " " + middle + " L " + headX + " " + middle;
  addSvg(svg, "path", { d: link1, class: "flow-link" });
  addSvg(svg, "path", { d: link1, class: "flow-link-stream" });
  const linkCentre = (encoderX + encoderWidth + headX) / 2;
  addText(svg, "[CLS] vector", { x: linkCentre, y: middle - 22, class: "flow-node-note", "text-anchor": "middle" });
  addText(svg, "768 numbers", { x: linkCentre, y: middle - 8, class: "flow-node-note", "text-anchor": "middle" });

  addSvg(svg, "rect", { x: headX, y: middle - 75, width: headWidth, height: 150, class: "flow-node" });
  addText(svg, "classification head", { x: headX + headWidth / 2, y: middle - 46, class: "flow-node-title", "text-anchor": "middle" });
  addText(svg, "768 → 768 → 59", { x: headX + headWidth / 2, y: middle - 16, class: "flow-node-note", "text-anchor": "middle" });
  addText(svg, "59 logits", { x: headX + headWidth / 2, y: middle + 2, class: "flow-node-note", "text-anchor": "middle" });
  addText(svg, "↓ softmax", { x: headX + headWidth / 2, y: middle + 30, class: "flow-node-title", "text-anchor": "middle" });
  addText(svg, "59 probabilities", { x: headX + headWidth / 2, y: middle + 48, class: "flow-node-note", "text-anchor": "middle" });

  const link2 = "M " + (headX + headWidth) + " " + middle + " L " + decisionX + " " + middle;
  addSvg(svg, "path", { d: link2, class: "flow-link" });
  addSvg(svg, "path", { d: link2, class: "flow-link-stream" });
  addSvg(svg, "rect", { x: decisionX, y: middle - 75, width: decisionWidth, height: 150, class: "flow-node" });
  addText(svg, "the highest", { x: decisionX + decisionWidth / 2, y: middle - 46, class: "flow-node-title", "text-anchor": "middle" });
  addText(svg, asPercent(result.probability), { x: decisionX + decisionWidth / 2, y: middle - 10, class: "flow-node-value", "text-anchor": "middle" });
  addSvg(svg, "rect", { x: decisionX + 10, y: middle + 8, width: decisionWidth - 20, height: 28, fill: "#000000" });
  addText(svg, result.intent, { x: decisionX + decisionWidth / 2, y: middle + 27, "text-anchor": "middle", class: "flow-intent" });
  addText(svg, "of 59 intents", { x: decisionX + decisionWidth / 2, y: middle + 56, class: "flow-node-note", "text-anchor": "middle" });

  // one line under the flow: what the numbers are, and what they are not
  const strongest = strongestWord(result);
  flowEquation.replaceChildren();
  const bold = (text) => { const element = document.createElement("b"); element.textContent = text; return element; };
  flowEquation.append(
    "P(", bold(result.intent), ") = ", bold(asPercent(result.probability)),
    "   ·   the word it needs most: ", bold(strongest.word), " (", bold(asPoints(strongest.change)), " without it)",
    "   ·   each row is a separate run without one word, so the changes do not add up, unlike naive Bayes",
  );
}

// The order test: the request and the same words in reverse order, side by side
function showOrderTest(text, result) {
  const reversed = result.reversed_order;
  const orderResult = document.getElementById("order-result");
  orderResult.replaceChildren();
  const isChanged = reversed.top_intent !== result.intent;
  const addCase = (caseText, figure, note, isHighlighted) => {
    const box = document.createElement("div");
    box.className = "order-case" + (isHighlighted ? " changed" : "");
    const textElement = document.createElement("span");
    textElement.className = "order-text";
    textElement.textContent = caseText;
    const figureElement = document.createElement("span");
    figureElement.className = "order-figure";
    figureElement.textContent = figure;
    const noteElement = document.createElement("span");
    noteElement.className = "order-note";
    noteElement.textContent = note;
    box.append(textElement, figureElement, noteElement);
    orderResult.append(box);
  };
  addCase(text, asPercent(result.probability), "P(" + result.intent + "), as typed", false);
  addCase(reversed.text, asPercent(reversed.probability),
    "P(" + result.intent + "), same words in reverse order" + (isChanged ? "; now " + reversed.top_intent + " " + asPercent(reversed.top_probability) : ""),
    Math.abs(reversed.probability - result.probability) >= 0.05);
  const sentence = document.createElement("p");
  sentence.className = "order-sentence";
  if (reversed.text === text.split(/\s+/).join(" ")) {
    sentence.textContent = "The reversed request is the same as the one typed: try a request with two or more different words.";
    orderResult.append(sentence);
    return;
  }
  sentence.textContent = "A bag-of-words model such as naive Bayes counts the same words in both, so it gives exactly the same " +
    "answer twice. DistilBERT reads the order: every token also gets a position embedding, so the order changes the " +
    "probability by " + asPoints(reversed.probability - result.probability) + ".";
  orderResult.append(sentence);
}

// The word whose removal lowers the probability most (the first word when none lowers it)
function strongestWord(result) {
  return result.words.reduce((best, word) => (word.change < best.change ? word : best), result.words[0]);
}
// The position of the first token of a word (1 when the word is unknown, the first token after [CLS])
function firstTokenOfWord(result, wordIndex) {
  const position = result.tokens.findIndex((token) => token.word_index === wordIndex);
  return position > 0 ? position : 1;
}

// Opens the attention of one word in part 1: chooses its first token and scrolls the lines view into sight
function openWordAttention(result, wordIndex) {
  view.chosenToken = firstTokenOfWord(result, wordIndex);
  drawAttention(view.chosenToken);
  attentionLines.scrollIntoView({ behavior: "smooth", block: "center" });
}

function showExplanation(result) {
  const largestChange = Math.max(0.05, ...result.words.map((word) => Math.abs(word.change)));
  // the token under focus at the start: the first token of the word that matters most (the largest drop without it),
  // so that the attention view opens on the word that decides
  view.chosenToken = firstTokenOfWord(result, strongestWord(result).word_index);
  buildLines(result);
  buildMatrix(result);
  buildHeadGrid(result);
  drawAttention(view.chosenToken);
  showTokenReading(result, largestChange);
  showFlow(result, largestChange);
  showOrderTest(view.shown.text, result);
  for (const card of [attentionCard, decisionCard]) {
    card.hidden = true;
    void card.offsetWidth;
    card.hidden = false;
  }
}

// --- History ---------------------------------------------------------------------------------------------------

function showHistory() {
  historyList.replaceChildren();
  for (const entry of history) {
    const item = document.createElement("li");
    item.title = "Show this result again";
    const pill = document.createElement("span");
    pill.className = "pill intent";
    pill.textContent = entry.result.intent;
    const text = document.createElement("span");
    text.className = "history-text";
    text.textContent = entry.text;
    const figures = document.createElement("span");
    figures.className = "history-figures";
    const probability = document.createElement("strong");
    probability.textContent = asPercent(entry.result.probability);
    figures.append(probability, " · model " + asMilliseconds(entry.result.model_latency_ms) + " · round trip " + asMilliseconds(entry.roundTripMs));
    item.addEventListener("click", () => {
      requestInput.value = entry.text;
      updateCharacterCount();
      display(entry);
    });
    item.append(pill, text, figures);
    historyList.append(item);
  }
}

// --- Input ---------------------------------------------------------------------------------------------------------

function updateCharacterCount() {
  const used = requestInput.value.length;
  characterCount.textContent = used + " / " + MAX_REQUEST_CHARACTERS + " characters";
  characterCount.classList.toggle("near-limit", MAX_REQUEST_CHARACTERS - used < 30);
}

// Shows one entry (a new result or one from the history)
function display(entry) {
  view.shown = entry;
  showResult(entry.result, entry.roundTripMs);
  showExplanation(entry.result);
}

async function onPredict() {
  const text = requestInput.value.trim();
  if (text === "") {
    errorMessage.textContent = "Please type a request first.";
    return;
  }
  errorMessage.textContent = "";
  predictButton.disabled = true;
  predictButton.textContent = "Predicting…";
  stopPlay();
  try {
    const { result, roundTripMs } = await requestPrediction(text);
    const entry = { text: text, result: result, roundTripMs: roundTripMs };
    display(entry);
    history.unshift(entry);
    showHistory();
  } catch (error) {
    errorMessage.textContent = "Could not get a prediction. Is the back end running? (" + error.message + ")";
    checkApi();
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Predict";
  }
}

predictButton.addEventListener("click", onPredict);
requestInput.addEventListener("input", updateCharacterCount);
requestInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
    event.preventDefault();
    onPredict();
  }
});
for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    requestInput.value = chip.dataset.text;
    updateCharacterCount();
    onPredict();
  });
}

buildControls();
checkApi();
updateCharacterCount();
