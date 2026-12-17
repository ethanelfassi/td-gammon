import initWasm, { WasmEngine } from "./pkg/backgammon_wasm.js";

const HISTORY_KEY = "bg_pwa_history_v1";
const SETTINGS_KEY = "bg_pwa_settings_v1";

const canvas = document.getElementById("boardCanvas");
const ctx = canvas.getContext("2d");

// Logical board coordinate system (adapts to mobile portrait vs landscape/desktop)
let W = 800;
let H = 500;
let MARGIN = 16;
let TRAY_W = 48;
let BAR_W = 36;
let PLAY_W = W - MARGIN * 2 - TRAY_W - BAR_W;
let PT_W = PLAY_W / 12;
let PT_H = 195;
let CHECKER_R = 17.5;

function updateLayout() {
  const portrait = window.innerWidth <= 640 && window.innerHeight > window.innerWidth;
  if (portrait) {
    W = 400;
    H = 520;
    MARGIN = 8;
    TRAY_W = 28;
    BAR_W = 24;
    PT_H = 212;
    PLAY_W = W - MARGIN * 2 - TRAY_W - BAR_W;
    PT_W = PLAY_W / 12;
    CHECKER_R = Math.min(PT_W * 0.46, 12.8);
  } else {
    W = 800;
    H = 500;
    MARGIN = 16;
    TRAY_W = 48;
    BAR_W = 36;
    PT_H = 195;
    PLAY_W = W - MARGIN * 2 - TRAY_W - BAR_W;
    PT_W = PLAY_W / 12;
    CHECKER_R = 17.5;
  }
}

let engine = null;
let gameState = null;
let pendingSteps = [];
let readyTurnIndex = null;
let selectedOrigin = null;
let showLastTurnArrows = false;
let botBusy = false;
let animating = false;
let animOverlay = null;
let diceAnimState = null; // null | { dice, scale }
let currentSavedId = null;

let reviewState = null; // null | { item, analysis, frameIndex }
let hoveredReviewMoves = null;

let settings = loadSettings();

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ==================== Web Audio (Zero-Asset Tactile Sounds) ====================
let audioCtx = null;
function ensureAudio() {
  if (!settings.sound) return null;
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) audioCtx = new AC();
  }
  if (audioCtx && audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function playWoodTap() {
  const ac = ensureAudio();
  if (!ac) return;
  const now = ac.currentTime;
  const osc = ac.createOscillator();
  const gain = ac.createGain();
  osc.type = "triangle";
  osc.frequency.setValueAtTime(210, now);
  osc.frequency.exponentialRampToValueAtTime(85, now + 0.055);
  gain.gain.setValueAtTime(0.18, now);
  gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
  osc.connect(gain);
  gain.connect(ac.destination);
  osc.start(now);
  osc.stop(now + 0.065);
}

function playDiceSound() {
  const ac = ensureAudio();
  if (!ac) return;
  [0, 0.055, 0.11].forEach((offset, i) => {
    const now = ac.currentTime + offset;
    const osc = ac.createOscillator();
    const gain = ac.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(340 + i * 70, now);
    osc.frequency.exponentialRampToValueAtTime(140, now + 0.035);
    gain.gain.setValueAtTime(0.12, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.04);
    osc.connect(gain);
    gain.connect(ac.destination);
    osc.start(now);
    osc.stop(now + 0.045);
  });
}

function playWinChime() {
  const ac = ensureAudio();
  if (!ac) return;
  [523.25, 659.25, 783.99].forEach((freq, i) => {
    const now = ac.currentTime + i * 0.09;
    const osc = ac.createOscillator();
    const gain = ac.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, now);
    gain.gain.setValueAtTime(0.14, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.25);
    osc.connect(gain);
    gain.connect(ac.destination);
    osc.start(now);
    osc.stop(now + 0.26);
  });
}

// ==================== Settings & History Storage ====================
function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (raw) return { botLevel: "td_gammon_2ply", humanColor: "white", evalBar: true, coach: true, manualConfirm: true, sound: true, ...JSON.parse(raw) };
  } catch {}
  return { botLevel: "td_gammon_2ply", humanColor: "white", evalBar: true, coach: true, manualConfirm: true, sound: true };
}

function saveSettings() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveHistory(items) {
  localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
}

function saveCurrentGameToHistory() {
  if (!engine || !gameState) return null;
  const gameJson = engine.export_game_json();
  const list = loadHistory();
  const id = currentSavedId || `g_${Date.now()}`;
  const existingIdx = list.findIndex((x) => x.id === id);
  const entry = {
    id,
    created_at: existingIdx >= 0 ? list[existingIdx].created_at : new Date().toISOString().slice(0, 19).replace("T", " "),
    white_agent: gameState.white_agent,
    black_agent: gameState.black_agent,
    turn_count: gameState.turn_count,
    outcome: gameState.outcome,
    game_json: gameJson,
    analysis: null,
  };
  if (existingIdx >= 0) list[existingIdx] = entry;
  else list.unshift(entry);
  saveHistory(list);
  currentSavedId = id;
  return entry;
}

// ==================== Canvas Geometry & Retina Sizing ====================
function resizeCanvas() {
  updateLayout();
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const targetW = Math.max(320, Math.round(rect.width * dpr));
  const targetH = Math.round((targetW * H) / W);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
}

function getPointGeometry(idx) {
  if (idx >= 12 && idx <= 17) {
    const col = idx - 12;
    return { x: MARGIN + col * PT_W + PT_W / 2, isTop: true };
  }
  if (idx >= 18 && idx <= 23) {
    const col = idx - 18;
    return { x: MARGIN + 6 * PT_W + BAR_W + col * PT_W + PT_W / 2, isTop: true };
  }
  if (idx >= 6 && idx <= 11) {
    const col = 11 - idx;
    return { x: MARGIN + col * PT_W + PT_W / 2, isTop: false };
  }
  const col = 5 - idx;
  return { x: MARGIN + 6 * PT_W + BAR_W + col * PT_W + PT_W / 2, isTop: false };
}

function getBarX() {
  return MARGIN + 6 * PT_W + BAR_W / 2;
}

function getTrayX() {
  return W - MARGIN - TRAY_W / 2;
}

// ==================== Move Chaining & Preview ====================
function applySingleMoveToBoard(board, turnPlayer, move) {
  const points = [...board.points];
  const bar = [...board.bar];
  const borne_off = [...board.borne_off];
  const isWhite = turnPlayer === "white";
  const pIdx = isWhite ? 0 : 1;
  const oppIdx = isWhite ? 1 : 0;
  const sign = isWhite ? 1 : -1;

  if (move.from_point === null) bar[pIdx] -= 1;
  else points[move.from_point] -= sign;

  if (move.to_point === null) borne_off[pIdx] += 1;
  else if (points[move.to_point] * sign === -1) {
    points[move.to_point] = sign;
    bar[oppIdx] += 1;
  } else {
    points[move.to_point] += sign;
  }
  return { points, bar, borne_off };
}

function computePreviewBoard(state, steps) {
  let b = { points: [...state.points], bar: [...state.bar], borne_off: [...state.borne_off] };
  for (const m of steps) b = applySingleMoveToBoard(b, state.turn, m);
  return b;
}

function getRemainingMovesForTurn(turn, steps) {
  const rem = [...turn.moves];
  for (const s of steps) {
    const idx = rem.findIndex((m) => m.from_point === s.from_point && m.to_point === s.to_point);
    if (idx === -1) return null;
    rem.splice(idx, 1);
  }
  return rem;
}

function getMatchingTurns(allTurns, steps) {
  return allTurns.filter((t) => getRemainingMovesForTurn(t, steps) !== null);
}

function canPlayMoveOnBoard(preview, turnPlayer, move) {
  const isWhite = turnPlayer === "white";
  const pIdx = isWhite ? 0 : 1;
  const sign = isWhite ? 1 : -1;
  if (preview.bar[pIdx] > 0 && move.from_point !== null) return false;
  if (move.from_point === null) {
    if (preview.bar[pIdx] <= 0) return false;
  } else if (preview.points[move.from_point] * sign <= 0) {
    return false;
  }
  if (move.to_point !== null && preview.points[move.to_point] * sign <= -2) return false;
  return true;
}

function getAvailableMoveChains() {
  if (!gameState || !gameState.dice || gameState.is_bot_turn || gameState.is_over) return [];
  const preview = computePreviewBoard(gameState, pendingSteps);
  const matching = getMatchingTurns(gameState.legal_turns || [], pendingSteps);
  const chainsByPair = new Map();

  function recordChain(origin, dest, steps) {
    const key = `${origin}->${dest}`;
    const hadHit = steps.slice(0, -1).some((s) => s.hit);
    const ex = chainsByPair.get(key);
    if (!ex || (!hadHit && ex.hadHit) || (hadHit === ex.hadHit && steps.length < ex.steps.length)) {
      chainsByPair.set(key, { origin, dest, steps, hadHit });
    }
  }

  function extend(origin, curBoard, remMoves, curChain) {
    const last = curChain[curChain.length - 1];
    recordChain(origin, last.to_point, curChain);
    if (last.to_point === null) return;
    for (let i = 0; i < remMoves.length; i++) {
      const nxt = remMoves[i];
      if (nxt.from_point !== last.to_point) continue;
      if (!canPlayMoveOnBoard(curBoard, gameState.turn, nxt)) continue;
      extend(
        origin,
        applySingleMoveToBoard(curBoard, gameState.turn, nxt),
        remMoves.slice(0, i).concat(remMoves.slice(i + 1)),
        curChain.concat([nxt])
      );
    }
  }

  for (const turn of matching) {
    const rem = getRemainingMovesForTurn(turn, pendingSteps);
    if (!rem || rem.length === 0) continue;
    for (let i = 0; i < rem.length; i++) {
      const first = rem[i];
      if (!canPlayMoveOnBoard(preview, gameState.turn, first)) continue;
      extend(
        first.from_point,
        applySingleMoveToBoard(preview, gameState.turn, first),
        rem.slice(0, i).concat(rem.slice(i + 1)),
        [first]
      );
    }
  }
  return Array.from(chainsByPair.values());
}

function autoSelectBarIfNeeded() {
  if (!gameState || !gameState.dice || gameState.is_bot_turn || gameState.is_over) return;
  const preview = computePreviewBoard(gameState, pendingSteps);
  const pIdx = gameState.turn === "white" ? 0 : 1;
  if (preview.bar[pIdx] > 0 && getAvailableMoveChains().some((c) => c.origin === null)) {
    selectedOrigin = "bar";
  }
}

// ==================== Board Drawing (EasyBrain Style) ====================
function drawBoard() {
  resizeCanvas();
  ctx.save();
  ctx.scale(canvas.width / W, canvas.height / H);
  ctx.clearRect(0, 0, W, H);

  // Outer wood frame
  ctx.fillStyle = "#261810";
  ctx.fillRect(0, 0, W, H);

  // Inner felt
  ctx.fillStyle = "#162520";
  ctx.fillRect(MARGIN, MARGIN, W - MARGIN * 2 - TRAY_W, H - MARGIN * 2);

  // Center bar
  const barLeft = MARGIN + 6 * PT_W;
  ctx.fillStyle = "#332116";
  ctx.fillRect(barLeft, MARGIN, BAR_W, H - MARGIN * 2);

  // Bear-off tray
  const trayLeft = W - MARGIN - TRAY_W + 5;
  ctx.fillStyle = "#1a1411";
  ctx.fillRect(trayLeft, MARGIN, TRAY_W - 5, H - MARGIN * 2);
  ctx.strokeStyle = "#4b3628";
  ctx.lineWidth = 2;
  ctx.strokeRect(trayLeft, MARGIN, TRAY_W - 5, H - MARGIN * 2);

  const chains = animOverlay || reviewState ? [] : getAvailableMoveChains();
  const validOrigins = new Set(chains.map((c) => (c.origin === null ? "bar" : c.origin)));
  const selectedVal = selectedOrigin === "bar" ? null : selectedOrigin;
  const validDests = new Set(
    selectedOrigin !== null
      ? chains.filter((c) => c.origin === selectedVal).map((c) => (c.dest === null ? "tray" : c.dest))
      : []
  );

  // 24 Triangles
  for (let idx = 0; idx < 24; idx++) {
    const { x, isTop } = getPointGeometry(idx);
    const x0 = x - PT_W / 2;
    const x1 = x + PT_W / 2;
    const yBase = isTop ? MARGIN : H - MARGIN;
    const yTip = isTop ? MARGIN + PT_H : H - MARGIN - PT_H;

    ctx.beginPath();
    ctx.moveTo(x0, yBase);
    ctx.lineTo(x1, yBase);
    ctx.lineTo(x, yTip);
    ctx.closePath();

    ctx.fillStyle = idx % 2 === 0 ? "#682412" : "#9a7752";
    ctx.fill();

    if (validDests.has(idx)) {
      ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
      ctx.fill();
      ctx.strokeStyle = "rgba(125, 211, 252, 0.9)";
      ctx.lineWidth = 2;
      ctx.stroke();

      const dotY = isTop ? MARGIN + PT_H - 14 : H - MARGIN - PT_H + 14;
      ctx.beginPath();
      ctx.arc(x, dotY, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = "#7dd3fc";
      ctx.fill();
    } else if (selectedOrigin === idx) {
      ctx.fillStyle = "rgba(250, 204, 21, 0.22)";
      ctx.fill();
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    } else if (selectedOrigin === null && validOrigins.has(idx)) {
      const hintY = isTop ? MARGIN + PT_H + 9 : H - MARGIN - PT_H - 9;
      ctx.beginPath();
      ctx.arc(x, hintY, 3, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(125, 211, 252, 0.55)";
      ctx.fill();
    }

    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.font = "9.5px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(String(idx + 1), x, isTop ? MARGIN - 5 : H - MARGIN + 12);
  }

  if (validDests.has("tray")) {
    ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
    ctx.fillRect(trayLeft, MARGIN, TRAY_W - 5, H - MARGIN * 2);
    ctx.strokeStyle = "#7dd3fc";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(trayLeft, MARGIN, TRAY_W - 5, H - MARGIN * 2);
  }

const INITIAL_PREVIEW_BOARD = {
  points: [-2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5, 5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2],
  bar: [0, 0],
  borne_off: [0, 0],
};

  const activeFrame = reviewState ? reviewState.analysis.frames[reviewState.frameIndex] : null;
  const activeTurn = activeFrame ? activeFrame.board.turn : gameState ? gameState.turn : "white";
  const activeIsOver = activeFrame ? activeFrame.is_final : gameState ? gameState.is_over : false;
  const preview = animOverlay
    ? animOverlay.board
    : activeFrame
    ? activeFrame.board
    : gameState
    ? computePreviewBoard(gameState, pendingSteps)
    : INITIAL_PREVIEW_BOARD;

  // Checkers on points
  for (let idx = 0; idx < 24; idx++) {
    const val = preview.points[idx];
    if (val === 0) continue;
    const isWhite = val > 0;
    const count = Math.abs(val);
    const { x, isTop } = getPointGeometry(idx);
    const visible = Math.min(count, 5);
    const step = count > 5 ? 28 : CHECKER_R * 2 - 2;
    for (let k = 0; k < visible; k++) {
      const y = isTop
        ? MARGIN + CHECKER_R + 3 + k * step
        : H - MARGIN - CHECKER_R - 3 - k * step;
      const sel = !animOverlay && !reviewState && selectedOrigin === idx && k === visible - 1;
      drawChecker(x, y, isWhite, k === visible - 1 && count > 5 ? count : null, sel);
    }
  }

  // Bar checkers
  const barX = getBarX();
  for (let k = 0; k < Math.min(preview.bar[0], 5); k++) {
    const sel = !animOverlay && !reviewState && selectedOrigin === "bar" && activeTurn === "white" && k === Math.min(preview.bar[0], 5) - 1;
    drawChecker(barX, H / 2 - 28 - k * 28, true, k === 4 && preview.bar[0] > 5 ? preview.bar[0] : null, sel);
  }
  for (let k = 0; k < Math.min(preview.bar[1], 5); k++) {
    const sel = !animOverlay && !reviewState && selectedOrigin === "bar" && activeTurn === "black" && k === Math.min(preview.bar[1], 5) - 1;
    drawChecker(barX, H / 2 + 28 + k * 28, false, k === 4 && preview.bar[1] > 5 ? preview.bar[1] : null, sel);
  }

  // Prison indicator
  const pIdx = activeTurn === "white" ? 0 : 1;
  if (!animOverlay && !reviewState && preview.bar[pIdx] > 0 && !activeIsOver) {
    ctx.fillStyle = "rgba(245, 158, 11, 0.14)";
    ctx.fillRect(barLeft + 2, MARGIN + 2, BAR_W - 4, H - MARGIN * 2 - 4);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(barLeft + 2, MARGIN + 2, BAR_W - 4, H - MARGIN * 2 - 4);
    ctx.fillStyle = "#f59e0b";
    ctx.font = "bold 8px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("PRISON", barX, H / 2 + 3);
  }

  // Borne-off tray
  const trayX = getTrayX() + 2;
  drawBorneOffStack(trayX, MARGIN + 10, preview.borne_off[1], false, 1);
  drawBorneOffStack(trayX, H - MARGIN - 10, preview.borne_off[0], true, -1);

  // On-board EasyBrain-style dice
  const diceToDraw = diceAnimState
    ? diceAnimState.dice
    : activeFrame
    ? activeFrame.dice
    : gameState && gameState.dice
    ? gameState.dice
    : null;
  if (diceToDraw) {
    const scale = diceAnimState ? diceAnimState.scale : 1.0;
    const isRightSide = activeTurn === "white";
    const baseX = isRightSide
      ? MARGIN + 6 * PT_W + BAR_W + 3 * PT_W
      : MARGIN + 3 * PT_W;
    const dieOffset = W < 500 ? 18 : 24;
    drawDie(baseX - dieOffset, H / 2, diceToDraw[0], scale);
    drawDie(baseX + dieOffset, H / 2, diceToDraw[1], scale);
  }

  if (animOverlay && animOverlay.flying) {
    drawChecker(animOverlay.flying.x, animOverlay.flying.y, animOverlay.flying.isWhite, null, true);
  }

  if (!animOverlay && reviewState && activeFrame) {
    if (activeFrame.played_move && activeFrame.played_move.moves.length > 0) {
      drawPreviewArrows(activeFrame.played_move.moves, activeFrame.player, "#f59e0b");
    }
    if (hoveredReviewMoves && hoveredReviewMoves.length > 0) {
      drawPreviewArrows(hoveredReviewMoves, activeFrame.player, "#38bdf8");
    }
  } else if (!animOverlay && showLastTurnArrows && gameState && gameState.last_turn && gameState.last_turn.moves.length > 0) {
    drawPreviewArrows(gameState.last_turn.moves, gameState.last_turn.player, "#f59e0b");
  }

  ctx.restore();
}

function drawChecker(x, y, isWhite, countLabel, isSelected = false) {
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.45)";
  ctx.shadowBlur = 3;
  ctx.shadowOffsetY = 1.5;

  ctx.beginPath();
  ctx.arc(x, y, CHECKER_R, 0, Math.PI * 2);
  ctx.fillStyle = isWhite ? "#f8fafc" : "#151a24";
  ctx.fill();

  ctx.shadowColor = "transparent";
  ctx.lineWidth = isSelected ? 3 : 2;
  ctx.strokeStyle = isSelected ? "#facc15" : isWhite ? "#1e293b" : "#94a3b8";
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(x, y, CHECKER_R - 4.5, 0, Math.PI * 2);
  ctx.lineWidth = 1;
  ctx.strokeStyle = isWhite ? "rgba(15,23,42,0.22)" : "rgba(255,255,255,0.18)";
  ctx.stroke();

  if (countLabel !== null) {
    ctx.fillStyle = isWhite ? "#0f172a" : "#f8fafc";
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(countLabel), x, y);
  }
  ctx.restore();
}

function drawDie(cx, cy, val, scale = 1.0) {
  const s = (W < 500 ? 27 : 34) * scale;
  const r = (W < 500 ? 5 : 6) * scale;
  const x = cx - s / 2;
  const y = cy - s / 2;

  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.5)";
  ctx.shadowBlur = 6;
  ctx.shadowOffsetY = 2;

  ctx.beginPath();
  ctx.roundRect(x, y, s, s, r);
  ctx.fillStyle = "#f8fafc";
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Pips
  const d = s * 0.26;
  const pipPositions = {
    1: [[0, 0]],
    2: [[-d, -d], [d, d]],
    3: [[-d, -d], [0, 0], [d, d]],
    4: [[-d, -d], [d, -d], [-d, d], [d, d]],
    5: [[-d, -d], [d, -d], [0, 0], [-d, d], [d, d]],
    6: [[-d, -d], [d, -d], [-d, 0], [d, 0], [-d, d], [d, d]],
  };
  ctx.fillStyle = "#0f172a";
  (pipPositions[val] || []).forEach(([dx, dy]) => {
    ctx.beginPath();
    ctx.arc(cx + dx, cy + dy, 2.8 * scale, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();
}

function drawBorneOffStack(x, startY, count, isWhite, dir) {
  const bw = Math.min(TRAY_W - 8, 32);
  for (let i = 0; i < count; i++) {
    const y = startY + dir * (i * 10 + 5);
    ctx.fillStyle = isWhite ? "#f8fafc" : "#151a24";
    ctx.strokeStyle = isWhite ? "#1e293b" : "#94a3b8";
    ctx.lineWidth = 1.2;
    ctx.fillRect(x - bw / 2, y - 4, bw, 7.5);
    ctx.strokeRect(x - bw / 2, y - 4, bw, 7.5);
  }
}

function coordForLocation(loc, isOrigin, playerColor) {
  if (loc === null) {
    if (isOrigin) {
      return { x: getBarX(), y: playerColor === "white" ? H / 2 - 34 : H / 2 + 34 };
    }
    return { x: getTrayX() + 2, y: playerColor === "white" ? H - MARGIN - 40 : MARGIN + 40 };
  }
  const { x, isTop } = getPointGeometry(loc);
  return { x, y: isTop ? MARGIN + 55 : H - MARGIN - 55 };
}

function drawPreviewArrows(moves, playerColor, defaultColor) {
  ctx.save();
  moves.forEach((m, i) => {
    const from = coordForLocation(m.from_point, true, playerColor);
    const to = coordForLocation(m.to_point, false, playerColor);
    const color = m.hit ? "#ef4444" : defaultColor;

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();

    const angle = Math.atan2(to.y - from.y, to.x - from.x);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(to.x, to.y);
    ctx.lineTo(to.x - 10 * Math.cos(angle - 0.4), to.y - 10 * Math.sin(angle - 0.4));
    ctx.lineTo(to.x - 10 * Math.cos(angle + 0.4), to.y - 10 * Math.sin(angle + 0.4));
    ctx.closePath();
    ctx.fill();

    const mx = (from.x + to.x) / 2;
    const my = (from.y + to.y) / 2;
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(mx, my, 8.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "bold 9.5px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(i + 1), mx, my);
  });
  ctx.restore();
}

// ==================== Animations ====================
function getCheckerCenterCoord(board, loc, isWhite, forLanding = false) {
  if (loc === null) {
    if (!forLanding) {
      const cnt = isWhite ? board.bar[0] : board.bar[1];
      const k = Math.max(0, Math.min(cnt, 5) - 1);
      return { x: getBarX(), y: isWhite ? H / 2 - 28 - k * 28 : H / 2 + 28 + k * 28 };
    }
    return { x: getTrayX() + 2, y: isWhite ? H - MARGIN - 40 : MARGIN + 40 };
  }
  const { x, isTop } = getPointGeometry(loc);
  const cnt = Math.abs(board.points[loc]);
  const vis = Math.min(forLanding ? cnt + 1 : Math.max(1, cnt), 5);
  const step = vis > 5 ? 28 : CHECKER_R * 2 - 2;
  const k = Math.max(0, vis - 1);
  return {
    x,
    y: isTop ? MARGIN + CHECKER_R + 3 + k * step : H - MARGIN - CHECKER_R - 3 - k * step,
  };
}

async function animateDiceRoll(finalDice) {
  animating = true;
  playDiceSound();
  for (let i = 0; i < 4; i++) {
    diceAnimState = {
      dice: [1 + Math.floor(Math.random() * 6), 1 + Math.floor(Math.random() * 6)],
      scale: 0.9 + (i % 2) * 0.14,
    };
    drawBoard();
    await sleep(48);
  }
  diceAnimState = { dice: finalDice, scale: 1.08 };
  drawBoard();
  await sleep(60);
  diceAnimState = null;
  animating = false;
  drawBoard();
}

async function animateMoveSequence(startBoard, playerColor, moves, durationPerHop = 155) {
  if (!moves || moves.length === 0) return;
  animating = true;
  const isWhite = playerColor === "white";
  const sign = isWhite ? 1 : -1;
  const pIdx = isWhite ? 0 : 1;
  let current = { points: [...startBoard.points], bar: [...startBoard.bar], borne_off: [...startBoard.borne_off] };

  for (const m of moves) {
    const fromPt = getCheckerCenterCoord(current, m.from_point, isWhite, false);
    const toPt = getCheckerCenterCoord(current, m.to_point, isWhite, true);
    const midBoard = { points: [...current.points], bar: [...current.bar], borne_off: [...current.borne_off] };
    if (m.from_point === null) midBoard.bar[pIdx] -= 1;
    else midBoard.points[m.from_point] -= sign;

    await new Promise((resolve) => {
      const t0 = performance.now();
      function frame(now) {
        const raw = Math.min(1, (now - t0) / durationPerHop);
        const t = 1 - Math.pow(1 - raw, 3);
        animOverlay = {
          board: midBoard,
          flying: {
            x: fromPt.x + (toPt.x - fromPt.x) * t,
            y: fromPt.y + (toPt.y - fromPt.y) * t,
            isWhite,
          },
        };
        drawBoard();
        if (raw < 1) requestAnimationFrame(frame);
        else resolve();
      }
      requestAnimationFrame(frame);
    });
    playWoodTap();
    current = applySingleMoveToBoard(current, playerColor, m);
  }

  animOverlay = null;
  animating = false;
  drawBoard();
}

// ==================== UI Rendering ====================
function renderUI() {
  if (reviewState) {
    renderReviewUI();
    return;
  }
  document.getElementById("playDock").classList.remove("hidden");
  document.getElementById("reviewDock").classList.add("hidden");

  if (!gameState) return;

  document.getElementById("whitePips").textContent = String(gameState.pip_counts.white);
  document.getElementById("blackPips").textContent = String(gameState.pip_counts.black);
  document.getElementById("whiteOff").textContent = `${gameState.borne_off[0]}/15`;
  document.getElementById("blackOff").textContent = `${gameState.borne_off[1]}/15`;
  document.getElementById("whitePill").classList.toggle("active", gameState.turn === "white" && !gameState.is_over);
  document.getElementById("blackPill").classList.toggle("active", gameState.turn === "black" && !gameState.is_over);

  const chip = document.getElementById("turnChip");
  if (gameState.is_over && gameState.outcome) {
    const w = gameState.outcome.winner === "white" ? "Blancs" : "Noirs";
    chip.textContent = `Victoire ${w} (${gameState.outcome.points} pt${gameState.outcome.points > 1 ? "s" : ""})`;
  } else if (gameState.is_bot_turn) {
    chip.textContent = botBusy ? "Bot réfléchit..." : "Tour du Bot";
  } else {
    chip.textContent = `Tour ${gameState.turn_count + 1}`;
  }

  const evalWrap = document.getElementById("evalBarWrap");
  if (settings.evalBar && gameState.eval) {
    const pct = Math.max(0, Math.min(100, gameState.eval.white_win_pct));
    const sign = gameState.eval.white_equity >= 0 ? "+" : "";
    document.getElementById("evalBarWhite").style.width = `${pct}%`;
    document.getElementById("evalLabel").textContent = `${pct.toFixed(0)}% (${sign}${gameState.eval.white_equity.toFixed(2)})`;
    evalWrap.classList.remove("hidden");
  } else {
    evalWrap.classList.add("hidden");
  }

  const coach = document.getElementById("coachBanner");
  const isPassTurn =
    gameState.dice &&
    !gameState.is_bot_turn &&
    (gameState.legal_turns || []).length === 1 &&
    gameState.legal_turns[0].moves.length === 0;
  if (isPassTurn) {
    coach.className = "coach-banner inaccuracy";
    coach.textContent = `Aucun coup possible avec [${gameState.dice.join(", ")}] — tour passé`;
  } else if (settings.coach && gameState.last_analysis) {
    const a = gameState.last_analysis;
    coach.className = `coach-banner ${a.grade}`;
    coach.textContent =
      a.grade === "best"
        ? `Coach : ${a.label} (${a.played_label})`
        : `Coach : ${a.label} (-${a.equity_loss.toFixed(2)}) · Meilleur : ${a.best_move_label}`;
  } else if (gameState.last_turn && gameState.last_turn.label.startsWith("PASS auto")) {
    coach.className = "coach-banner";
    coach.textContent = `${gameState.last_turn.player === "white" ? "Blancs" : "Noirs"} : ${gameState.last_turn.label}`;
  } else {
    coach.className = "coach-banner hidden";
  }

  const busy = botBusy || animating;
  const rollBtn = document.getElementById("rollBtn");
  const undoBtn = document.getElementById("undoBtn");
  const confirmBtn = document.getElementById("confirmBtn");
  const dock = document.getElementById("playDock");

  rollBtn.disabled = busy || gameState.is_over || gameState.dice !== null || gameState.is_bot_turn;
  undoBtn.disabled = busy || (pendingSteps.length === 0 && readyTurnIndex === null);

  if (readyTurnIndex !== null && !gameState.is_bot_turn && !gameState.is_over) {
    rollBtn.classList.add("hidden");
    confirmBtn.classList.remove("hidden");
    confirmBtn.disabled = busy;
    dock.classList.add("has-confirm");
  } else {
    confirmBtn.classList.add("hidden");
    rollBtn.classList.remove("hidden");
    dock.classList.remove("has-confirm");
  }

  drawBoard();
}

// ==================== Game Loop ====================
function startNewGame() {
  if (!engine) return;
  reviewState = null;
  botBusy = false;
  animating = false;
  animOverlay = null;
  pendingSteps = [];
  readyTurnIndex = null;
  selectedOrigin = null;
  showLastTurnArrows = false;
  currentSavedId = null;

  const whiteAgent = settings.humanColor === "white" ? "human" : settings.botLevel;
  const blackAgent = settings.humanColor === "black" ? "human" : settings.botLevel;
  const seed = BigInt(Date.now() % 1_000_000_000);
  gameState = JSON.parse(engine.new_game("human_vs_bot", whiteAgent, blackAgent, seed));
  renderUI();

  if (gameState.is_bot_turn) {
    runBotTurnWithCooldown();
  }
}

async function runBotTurnWithCooldown() {
  if (!engine || !gameState || !gameState.is_bot_turn || gameState.is_over || botBusy) return;
  botBusy = true;
  renderUI();
  try {
    while (gameState && gameState.is_bot_turn && !gameState.is_over) {
      await sleep(360);
      if (!gameState || gameState.is_over || !gameState.is_bot_turn) break;
      gameState = JSON.parse(engine.roll_dice());
      showLastTurnArrows = false;
      await animateDiceRoll(gameState.dice);
      renderUI();

      await sleep(520);
      if (!gameState || gameState.is_over || !gameState.is_bot_turn) break;
      const prevBoard = { points: [...gameState.points], bar: [...gameState.bar], borne_off: [...gameState.borne_off] };
      const nextState = JSON.parse(engine.apply_bot_step());
      if (nextState.last_turn && nextState.last_turn.moves.length > 0 && !nextState.last_turn.label.startsWith("PASS auto")) {
        await animateMoveSequence(prevBoard, nextState.last_turn.player, nextState.last_turn.moves, 165);
      }
      gameState = nextState;
      showLastTurnArrows = true;
      autoSelectBarIfNeeded();
      if (gameState.is_over) {
        playWinChime();
        saveCurrentGameToHistory();
      }
      renderUI();
    }
  } finally {
    botBusy = false;
    renderUI();
  }
}

async function submitHumanTurn(turnIdx) {
  if (!engine || botBusy || animating) return;
  selectedOrigin = null;
  pendingSteps = [];
  readyTurnIndex = null;
  showLastTurnArrows = false;

  gameState = JSON.parse(engine.apply_human_turn(turnIdx));
  if (gameState.is_over) {
    playWinChime();
    saveCurrentGameToHistory();
  }
  renderUI();

  if (gameState.is_bot_turn && !gameState.is_over) {
    await runBotTurnWithCooldown();
  }
}

// ==================== Touch / Click Interaction ====================
canvas.addEventListener("click", async (e) => {
  if (reviewState || botBusy || animating || !gameState || !gameState.dice || gameState.is_bot_turn || gameState.is_over) {
    return;
  }

  const rect = canvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * W;
  const y = ((e.clientY - rect.top) / rect.height) * H;

  let target = undefined;
  const barLeft = MARGIN + 6 * PT_W;
  const trayLeft = W - MARGIN - TRAY_W + 5;

  if (x >= trayLeft) target = "tray";
  else if (x >= barLeft && x <= barLeft + BAR_W) target = "bar";
  else {
    for (let idx = 0; idx < 24; idx++) {
      const geo = getPointGeometry(idx);
      const inX = Math.abs(x - geo.x) <= PT_W / 2;
      const inY = geo.isTop
        ? y >= MARGIN && y <= MARGIN + PT_H + 16
        : y >= H - MARGIN - PT_H - 16 && y <= H - MARGIN;
      if (inX && inY) {
        target = idx;
        break;
      }
    }
  }

  if (target === undefined) {
    selectedOrigin = null;
    autoSelectBarIfNeeded();
    renderUI();
    return;
  }

  const chains = getAvailableMoveChains();

  if (selectedOrigin !== null) {
    const originVal = selectedOrigin === "bar" ? null : selectedOrigin;
    const destVal = target === "tray" ? null : target === "bar" ? undefined : target;
    if (destVal !== undefined) {
      const chosen = chains.find((c) => c.origin === originVal && c.dest === destVal);
      if (chosen) {
        const previewBefore = computePreviewBoard(gameState, pendingSteps);
        selectedOrigin = null;
        await animateMoveSequence(previewBefore, gameState.turn, chosen.steps, 140);

        pendingSteps.push(...chosen.steps);
        const matching = getMatchingTurns(gameState.legal_turns || [], pendingSteps);
        const completed = matching.find((t) => t.moves.length === pendingSteps.length);
        if (completed) {
          if (!settings.manualConfirm) {
            await submitHumanTurn(completed.index);
          } else {
            readyTurnIndex = completed.index;
            renderUI();
          }
        } else {
          readyTurnIndex = null;
          autoSelectBarIfNeeded();
          renderUI();
        }
        return;
      }
    }
  }

  if (target !== "tray") {
    const originVal = target === "bar" ? null : target;
    if (chains.some((c) => c.origin === originVal)) {
      selectedOrigin = selectedOrigin === target ? null : target;
      if (selectedOrigin === null) autoSelectBarIfNeeded();
      renderUI();
      return;
    }
  }

  selectedOrigin = null;
  autoSelectBarIfNeeded();
  renderUI();
});

document.getElementById("rollBtn").addEventListener("click", async () => {
  if (!engine || botBusy || animating) return;
  showLastTurnArrows = false;
  selectedOrigin = null;
  pendingSteps = [];
  readyTurnIndex = null;
  gameState = JSON.parse(engine.roll_dice());
  await animateDiceRoll(gameState.dice);
  const turns = gameState.legal_turns || [];
  if (turns.length === 1 && turns[0].moves.length === 0) {
    const coach = document.getElementById("coachBanner");
    coach.className = "coach-banner inaccuracy";
    coach.textContent = `Aucun coup possible avec [${gameState.dice.join(", ")}] — tour passé`;
    renderUI();
    await sleep(850);
    await submitHumanTurn(turns[0].index);
    return;
  }
  autoSelectBarIfNeeded();
  renderUI();
});

document.getElementById("confirmBtn").addEventListener("click", () => {
  if (readyTurnIndex !== null) submitHumanTurn(readyTurnIndex);
});

document.getElementById("undoBtn").addEventListener("click", () => {
  if (botBusy || animating || (pendingSteps.length === 0 && readyTurnIndex === null)) return;
  if (pendingSteps.length > 0) pendingSteps.pop();
  readyTurnIndex = null;
  selectedOrigin = null;
  autoSelectBarIfNeeded();
  renderUI();
});

document.getElementById("newGameBtn").addEventListener("click", startNewGame);

// ==================== Review Mode (2-Ply Offline in WASM) ====================
function drawEvalGraph() {
  const gCanvas = document.getElementById("evalGraphCanvas");
  const gCtx = gCanvas.getContext("2d");
  const gw = gCanvas.width;
  const gh = gCanvas.height;
  gCtx.clearRect(0, 0, gw, gh);
  if (!reviewState) return;
  const frames = reviewState.analysis.frames;
  if (frames.length === 0) return;

  gCtx.strokeStyle = "rgba(148,163,184,0.25)";
  gCtx.lineWidth = 1;
  gCtx.beginPath();
  gCtx.moveTo(0, gh / 2);
  gCtx.lineTo(gw, gh / 2);
  gCtx.stroke();

  const stepX = frames.length > 1 ? gw / (frames.length - 1) : gw;
  gCtx.beginPath();
  gCtx.moveTo(0, gh);
  frames.forEach((f, i) => {
    const pct = f.eval ? f.eval.white_win_pct : 50;
    gCtx.lineTo(i * stepX, gh - (Math.max(0, Math.min(100, pct)) / 100) * gh);
  });
  gCtx.lineTo((frames.length - 1) * stepX, gh);
  gCtx.closePath();
  gCtx.fillStyle = "rgba(248,250,252,0.16)";
  gCtx.fill();

  gCtx.beginPath();
  frames.forEach((f, i) => {
    const pct = f.eval ? f.eval.white_win_pct : 50;
    const x = i * stepX;
    const y = gh - (Math.max(0, Math.min(100, pct)) / 100) * gh;
    if (i === 0) gCtx.moveTo(x, y);
    else gCtx.lineTo(x, y);
  });
  gCtx.strokeStyle = "#f8fafc";
  gCtx.lineWidth = 2;
  gCtx.stroke();

  const curX = reviewState.frameIndex * stepX;
  gCtx.strokeStyle = "#38bdf8";
  gCtx.lineWidth = 2;
  gCtx.beginPath();
  gCtx.moveTo(curX, 0);
  gCtx.lineTo(curX, gh);
  gCtx.stroke();
}

function luckVerdict(netAbs) {
  if (netAbs < 0.25) return "Dés équilibrés";
  if (netAbs < 0.8) return "Légèrement chanceux";
  if (netAbs < 1.6) return "Chanceux";
  return "Très chanceux";
}

function renderReviewSummary() {
  const box = document.getElementById("reviewSummary");
  const sm = reviewState.analysis.summary;
  box.innerHTML = "";
  [
    { key: "white", label: `Blancs (${reviewState.item.white_agent})` },
    { key: "black", label: `Noirs (${reviewState.item.black_agent})` },
  ].forEach(({ key, label }) => {
    const s = sm[key];
    const acc = s.accuracy_pct !== null ? `${s.accuracy_pct.toFixed(1)}%` : "N/A";
    const hasLuck = s.total_luck !== null && s.total_luck !== undefined;
    const luck = hasLuck ? `${s.total_luck >= 0 ? "+" : ""}${s.total_luck.toFixed(2)}` : "N/A";
    const luckCls = !hasLuck ? "luck-neutral" : s.total_luck >= 0 ? "luck-pos" : "luck-neg";
    const card = document.createElement("div");
    card.className = "summary-card";
    card.innerHTML = `
      <div class="summary-head"><span>${label}</span><span class="acc-badge">${acc}</span></div>
      <div class="history-sub">Chance tot. : <span class="${luckCls}">${luck} eq</span> · Blunders ${s.blunder} · Impréc ${s.inaccuracy}</div>
    `;
    box.appendChild(card);
  });

  if (sm.white.total_luck !== null && sm.white.total_luck !== undefined && sm.black.total_luck !== null && sm.black.total_luck !== undefined) {
    const lw = sm.white.total_luck;
    const lb = sm.black.total_luck;
    const net = lw - lb;
    const absNet = Math.abs(net);
    const verdict = luckVerdict(absNet);
    const who = absNet < 0.25 ? "" : net > 0 ? "Blancs " : "Noirs ";
    const netStr = `${net >= 0 ? "+" : ""}${net.toFixed(2)} eq`;
    const gCard = document.createElement("div");
    gCard.className = "luck-global-card";
    gCard.innerHTML = `
      <span><strong>Chance globale :</strong> ${who}${verdict} (${netStr})</span>
      <span class="history-sub">B ${lw >= 0 ? "+" : ""}${lw.toFixed(2)} · N ${lb >= 0 ? "+" : ""}${lb.toFixed(2)}</span>
    `;
    box.appendChild(gCard);
  }
}

function renderReviewUI() {
  const { analysis, frameIndex } = reviewState;
  const frames = analysis.frames;
  const frame = frames[frameIndex];

  document.getElementById("playDock").classList.add("hidden");
  document.getElementById("reviewDock").classList.remove("hidden");
  document.getElementById("revCounter").textContent = `${frameIndex + 1}/${frames.length}`;
  const slider = document.getElementById("reviewSlider");
  slider.max = String(Math.max(0, frames.length - 1));
  slider.value = String(frameIndex);

  document.getElementById("whitePips").textContent = String(frame.board.pip_counts.white);
  document.getElementById("blackPips").textContent = String(frame.board.pip_counts.black);
  document.getElementById("whiteOff").textContent = `${frame.board.borne_off[0]}/15`;
  document.getElementById("blackOff").textContent = `${frame.board.borne_off[1]}/15`;

  const chip = document.getElementById("turnChip");
  if (frame.is_final) {
    chip.textContent = "Fin";
  } else {
    const luckStr = frame.luck !== null && frame.luck !== undefined
      ? ` · Chance ${frame.luck >= 0 ? "+" : ""}${frame.luck.toFixed(2)}`
      : "";
    chip.textContent = `T${frame.turn_number}${luckStr}`;
  }

  const evalWrap = document.getElementById("evalBarWrap");
  if (frame.eval) {
    const pct = Math.max(0, Math.min(100, frame.eval.white_win_pct));
    const sign = frame.eval.white_equity >= 0 ? "+" : "";
    document.getElementById("evalBarWhite").style.width = `${pct}%`;
    document.getElementById("evalLabel").textContent = `${pct.toFixed(0)}% (${sign}${frame.eval.white_equity.toFixed(2)})`;
    evalWrap.classList.remove("hidden");
  } else {
    evalWrap.classList.add("hidden");
  }

  const coach = document.getElementById("coachBanner");
  if (frame.played_move && frame.played_move.grade) {
    const pm = frame.played_move;
    coach.className = `coach-banner ${pm.grade}`;
    coach.textContent = `Joué (#${pm.rank}) : ${pm.label} · ${pm.grade_label} (-${pm.equity_loss.toFixed(2)})`;
  } else {
    coach.className = "coach-banner hidden";
  }

  const list = document.getElementById("topMovesList");
  list.innerHTML = "";
  (frame.top_moves || []).forEach((tm) => {
    const row = document.createElement("div");
    row.className = tm.is_played ? "top-move-item is-played" : "top-move-item";
    const sign = tm.equity >= 0 ? "+" : "";
    const loss = tm.equity_loss > 0 ? `(-${tm.equity_loss.toFixed(2)})` : "(best)";
    row.innerHTML = `<span>#${tm.rank} ${tm.label}${tm.is_played ? " ★" : ""}</span><span>${sign}${tm.equity.toFixed(2)} ${loss}</span>`;
    row.addEventListener("click", () => {
      hoveredReviewMoves = hoveredReviewMoves === tm.moves ? null : tm.moves;
      drawBoard();
    });
    list.appendChild(row);
  });

  drawEvalGraph();
  drawBoard();
}

function setReviewFrame(idx) {
  if (!reviewState) return;
  reviewState.frameIndex = Math.max(0, Math.min(reviewState.analysis.frames.length - 1, idx));
  hoveredReviewMoves = null;
  renderReviewUI();
}

document.getElementById("exitReviewBtn").addEventListener("click", () => {
  reviewState = null;
  hoveredReviewMoves = null;
  renderUI();
});
document.getElementById("revFirstBtn").addEventListener("click", () => setReviewFrame(0));
document.getElementById("revPrevBtn").addEventListener("click", () => setReviewFrame(reviewState.frameIndex - 1));
document.getElementById("revNextBtn").addEventListener("click", () => setReviewFrame(reviewState.frameIndex + 1));
document.getElementById("revLastBtn").addEventListener("click", () => setReviewFrame(999999));
document.getElementById("reviewSlider").addEventListener("input", (e) => setReviewFrame(parseInt(e.target.value, 10)));
document.getElementById("evalGraphCanvas").addEventListener("click", (e) => {
  if (!reviewState) return;
  const r = e.target.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  setReviewFrame(Math.round(ratio * (reviewState.analysis.frames.length - 1)));
});

// ==================== History & Tabs & Settings ====================
function switchTab(tabId) {
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === tabId));
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  if (tabId === "historyView") renderHistoryList();
  if (tabId === "boardView") drawBoard();
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

function renderHistoryList() {
  const list = loadHistory();
  const container = document.getElementById("historyList");
  const emptyMsg = document.getElementById("historyEmpty");
  container.innerHTML = "";
  emptyMsg.classList.toggle("hidden", list.length > 0);

  list.forEach((item) => {
    const card = document.createElement("div");
    card.className = "history-card";
    const out = item.outcome
      ? `${item.outcome.winner === "white" ? "Blancs" : "Noirs"} (${item.outcome.points} pt${item.outcome.points > 1 ? "s" : ""})`
      : "En cours";
    let extra = item.analysis ? " · Analysée ✓" : "";
    if (item.analysis && item.analysis.summary) {
      const lw = item.analysis.summary.white.total_luck;
      const lb = item.analysis.summary.black.total_luck;
      if (lw !== null && lb !== null) {
        extra += ` · Chance B:${lw >= 0 ? "+" : ""}${lw.toFixed(2)} N:${lb >= 0 ? "+" : ""}${lb.toFixed(2)}`;
      }
    }
    card.innerHTML = `
      <div class="history-info">
        <strong>${item.white_agent} vs ${item.black_agent} — ${out}</strong>
        <span class="history-sub">${item.created_at} · ${item.turn_count} tours${extra}</span>
      </div>
      <div class="history-btns"></div>
    `;
    const btns = card.querySelector(".history-btns");
    const revBtn = document.createElement("button");
    revBtn.className = "dock-btn primary";
    revBtn.textContent = item.analysis ? "Revoir" : "Analyser";
    revBtn.addEventListener("click", () => {
      if (!item.analysis && engine) {
        item.analysis = JSON.parse(engine.analyze_game_json(item.game_json));
        const all = loadHistory();
        const idx = all.findIndex((x) => x.id === item.id);
        if (idx >= 0) {
          all[idx].analysis = item.analysis;
          saveHistory(all);
        }
      }
      reviewState = { item, analysis: item.analysis, frameIndex: 0 };
      hoveredReviewMoves = null;
      renderReviewSummary();
      switchTab("boardView");
      renderReviewUI();
    });

    const delBtn = document.createElement("button");
    delBtn.className = "dock-btn secondary";
    delBtn.textContent = "Suppr";
    delBtn.addEventListener("click", () => {
      saveHistory(loadHistory().filter((x) => x.id !== item.id));
      renderHistoryList();
    });

    btns.appendChild(revBtn);
    btns.appendChild(delBtn);
    container.appendChild(card);
  });
}

document.getElementById("saveCurrentBtn").addEventListener("click", () => {
  saveCurrentGameToHistory();
  renderHistoryList();
});

// Settings bindings
function syncSettingsUI() {
  document.getElementById("botLevelSelect").value = settings.botLevel;
  document.getElementById("humanColorSelect").value = settings.humanColor;
  document.getElementById("toggleEvalBar").checked = settings.evalBar;
  document.getElementById("toggleCoach").checked = settings.coach;
  document.getElementById("toggleManualConfirm").checked = settings.manualConfirm;
  document.getElementById("toggleSound").checked = settings.sound;
}

["botLevelSelect", "humanColorSelect", "toggleEvalBar", "toggleCoach", "toggleManualConfirm", "toggleSound"].forEach((id) => {
  document.getElementById(id).addEventListener("change", () => {
    settings.botLevel = document.getElementById("botLevelSelect").value;
    settings.humanColor = document.getElementById("humanColorSelect").value;
    settings.evalBar = document.getElementById("toggleEvalBar").checked;
    settings.coach = document.getElementById("toggleCoach").checked;
    settings.manualConfirm = document.getElementById("toggleManualConfirm").checked;
    settings.sound = document.getElementById("toggleSound").checked;
    saveSettings();
    renderUI();
  });
});

window.addEventListener("resize", drawBoard);

// ==================== Bootstrap WASM + Weights + Service Worker ====================
async function bootstrap() {
  syncSettingsUI();
  // Draw the starting board immediately (<50ms) while WASM + weights load in parallel
  document.getElementById("turnChip").textContent = "Chargement...";
  document.getElementById("rollBtn").disabled = true;
  drawBoard();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }
  const statusEl = document.getElementById("wasmStatus");
  try {
    const [, weightsBuf] = await Promise.all([
      initWasm(),
      fetch("./assets/td_best.bin")
        .then((r) => (r.ok ? r.arrayBuffer().then((b) => new Uint8Array(b)) : null))
        .catch(() => null),
    ]);
    engine = new WasmEngine();
    if (weightsBuf) {
      engine.load_weights(weightsBuf);
      statusEl.textContent = `Moteur WASM + IA TD-Gammon chargés (${(weightsBuf.length / 1024).toFixed(0)} Ko, 100% hors-ligne).`;
    } else {
      statusEl.textContent = "Moteur WASM prêt (mode Heuristique).";
    }
    startNewGame();
  } catch (err) {
    statusEl.textContent = `Erreur WASM: ${err}`;
    document.getElementById("turnChip").textContent = "Erreur";
  }
}

bootstrap();
