const canvas = document.getElementById("boardCanvas");
const ctx = canvas.getContext("2d");

let gameState = null;
let hoveredTurn = null;
let pendingSteps = []; // [{ from_point, to_point, die, hit }]
let readyTurnIndex = null; // non-null when human has a complete turn ready to confirm
let selectedOrigin = null; // null | "bar" | 0..23
let showLastTurnArrows = false;
let botBusy = false;
let animating = false;
let animOverlay = null; // { board, flying: { x, y, isWhite } }
let autoPlayTimer = null;
let reviewState = null; // null | { data, frameIndex }
let activeJsonTab = "position";
let cachedExport = { position_json: "", game_json: "" };

// Geometry constants for 960x600 canvas
const W = 960;
const H = 600;
const MARGIN = 24;
const TRAY_W = 68;
const BAR_W = 48;
const PLAY_W = W - MARGIN * 2 - TRAY_W - BAR_W;
const PT_W = PLAY_W / 12;
const PT_H = 228;
const CHECKER_R = 20;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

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

async function api(url, method = "GET", body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || "API error");
  }
  return data;
}

function applySingleMoveToBoard(board, turnPlayer, move) {
  const points = [...board.points];
  const bar = [...board.bar];
  const borne_off = [...board.borne_off];
  const isWhite = turnPlayer === "white";
  const pIdx = isWhite ? 0 : 1;
  const oppIdx = isWhite ? 1 : 0;
  const sign = isWhite ? 1 : -1;

  if (move.from_point === null) {
    bar[pIdx] -= 1;
  } else {
    points[move.from_point] -= sign;
  }
  if (move.to_point === null) {
    borne_off[pIdx] += 1;
  } else {
    if (points[move.to_point] * sign === -1) {
      points[move.to_point] = sign;
      bar[oppIdx] += 1;
    } else {
      points[move.to_point] += sign;
    }
  }
  return { points, bar, borne_off };
}

function computePreviewBoard(state, steps) {
  let b = {
    points: [...state.points],
    bar: [...state.bar],
    borne_off: [...state.borne_off],
  };
  for (const m of steps) {
    b = applySingleMoveToBoard(b, state.turn, m);
  }
  return b;
}

function getRemainingMovesForTurn(turn, steps) {
  const remaining = [...turn.moves];
  for (const s of steps) {
    const matchIdx = remaining.findIndex(
      (m) => m.from_point === s.from_point && m.to_point === s.to_point
    );
    if (matchIdx === -1) return null;
    remaining.splice(matchIdx, 1);
  }
  return remaining;
}

function getMatchingTurns(allTurns, steps) {
  return allTurns.filter((t) => getRemainingMovesForTurn(t, steps) !== null);
}

function canPlayMoveOnBoard(preview, turnPlayer, move) {
  const isWhite = turnPlayer === "white";
  const pIdx = isWhite ? 0 : 1;
  const sign = isWhite ? 1 : -1;

  if (preview.bar[pIdx] > 0 && move.from_point !== null) {
    return false;
  }
  if (move.from_point === null) {
    if (preview.bar[pIdx] <= 0) return false;
  } else {
    if (preview.points[move.from_point] * sign <= 0) return false;
  }
  if (move.to_point !== null) {
    if (preview.points[move.to_point] * sign <= -2) return false;
  }
  return true;
}

/**
 * Computes all single and chained multi-die moves reachable from `preview`.
 * Example: if dice are 3 and 4, a checker can move +3, +4, or +7 (via 3+4 or 4+3).
 * Returns [{ origin, dest, steps, totalDice }].
 */
function getAvailableMoveChains() {
  if (!gameState || !gameState.dice || gameState.is_bot_turn || gameState.is_over) {
    return [];
  }
  const preview = computePreviewBoard(gameState, pendingSteps);
  const matching = getMatchingTurns(gameState.legal_turns || [], pendingSteps);
  const chainsByPair = new Map();

  function recordChain(origin, dest, steps) {
    const key = `${origin}->${dest}`;
    const hadIntermediateHit = steps.slice(0, -1).some((s) => s.hit);
    const existing = chainsByPair.get(key);
    // Prefer shorter hop count or non-hitting intermediate path if multiple reach same dest
    if (
      !existing ||
      (!hadIntermediateHit && existing.hadIntermediateHit) ||
      (hadIntermediateHit === existing.hadIntermediateHit && steps.length < existing.steps.length)
    ) {
      chainsByPair.set(key, {
        origin,
        dest,
        steps,
        totalDice: steps.reduce((acc, m) => acc + m.die, 0),
        hadIntermediateHit,
      });
    }
  }

  function extendChain(origin, currentBoard, remainingMoves, currentChain) {
    const lastMove = currentChain[currentChain.length - 1];
    recordChain(origin, lastMove.to_point, currentChain);

    if (lastMove.to_point === null) return; // Cannot continue after bearing off

    for (let i = 0; i < remainingMoves.length; i++) {
      const nextMove = remainingMoves[i];
      if (nextMove.from_point !== lastMove.to_point) continue;
      if (!canPlayMoveOnBoard(currentBoard, gameState.turn, nextMove)) continue;

      const nextBoard = applySingleMoveToBoard(currentBoard, gameState.turn, nextMove);
      const nextRem = remainingMoves.slice(0, i).concat(remainingMoves.slice(i + 1));
      extendChain(origin, nextBoard, nextRem, currentChain.concat([nextMove]));
    }
  }

  for (const turn of matching) {
    const rem = getRemainingMovesForTurn(turn, pendingSteps);
    if (!rem || rem.length === 0) continue;

    for (let i = 0; i < rem.length; i++) {
      const firstMove = rem[i];
      if (!canPlayMoveOnBoard(preview, gameState.turn, firstMove)) continue;
      const nextBoard = applySingleMoveToBoard(preview, gameState.turn, firstMove);
      const nextRem = rem.slice(0, i).concat(rem.slice(i + 1));
      extendChain(firstMove.from_point, nextBoard, nextRem, [firstMove]);
    }
  }

  return Array.from(chainsByPair.values());
}

function autoSelectBarIfNeeded() {
  if (!gameState || !gameState.dice || gameState.is_bot_turn || gameState.is_over) return;
  const preview = computePreviewBoard(gameState, pendingSteps);
  const pIdx = gameState.turn === "white" ? 0 : 1;
  if (preview.bar[pIdx] > 0) {
    const chains = getAvailableMoveChains();
    if (chains.some((c) => c.origin === null)) {
      selectedOrigin = "bar";
    }
  }
}

function getCheckerCenterCoord(board, loc, isWhite, forLanding = false) {
  if (loc === null) {
    if (!forLanding) {
      const barCount = isWhite ? board.bar[0] : board.bar[1];
      const k = Math.max(0, Math.min(barCount, 5) - 1);
      const y = isWhite ? H / 2 - 34 - k * 34 : H / 2 + 34 + k * 34;
      return { x: getBarX(), y };
    }
    const y = isWhite ? H - MARGIN - 50 : MARGIN + 50;
    return { x: getTrayX() + 3, y };
  }
  const { x, isTop } = getPointGeometry(loc);
  const count = Math.abs(board.points[loc]);
  const visible = Math.min(forLanding ? count + 1 : Math.max(1, count), 5);
  const step = visible > 5 ? 34 : CHECKER_R * 2 - 2;
  const k = Math.max(0, visible - 1);
  const y = isTop
    ? MARGIN + CHECKER_R + 4 + k * step
    : H - MARGIN - CHECKER_R - 4 - k * step;
  return { x, y };
}

function drawBoard() {
  ctx.clearRect(0, 0, W, H);

  // Outer wood frame
  ctx.fillStyle = "#261810";
  ctx.fillRect(0, 0, W, H);

  // Inner felt
  ctx.fillStyle = "#16231f";
  ctx.fillRect(MARGIN, MARGIN, W - MARGIN * 2 - TRAY_W, H - MARGIN * 2);

  // Bar
  const barLeft = MARGIN + 6 * PT_W;
  ctx.fillStyle = "#332116";
  ctx.fillRect(barLeft, MARGIN, BAR_W, H - MARGIN * 2);

  // Bear-off tray
  const trayLeft = W - MARGIN - TRAY_W + 6;
  ctx.fillStyle = "#1a1411";
  ctx.fillRect(trayLeft, MARGIN, TRAY_W - 6, H - MARGIN * 2);
  ctx.strokeStyle = "#4b3628";
  ctx.lineWidth = 2;
  ctx.strokeRect(trayLeft, MARGIN, TRAY_W - 6, H - MARGIN * 2);

  const chains = animOverlay || reviewState ? [] : getAvailableMoveChains();
  const validOrigins = new Set(chains.map((c) => (c.origin === null ? "bar" : c.origin)));
  const selectedOriginVal = selectedOrigin === "bar" ? null : selectedOrigin;
  const validDests = new Set(
    selectedOrigin !== null
      ? chains
          .filter((c) => c.origin === selectedOriginVal)
          .map((c) => (c.dest === null ? "tray" : c.dest))
      : []
  );

  // Draw 24 triangles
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

    const isDark = idx % 2 === 0;
    ctx.fillStyle = isDark ? "#682412" : "#9a7752";
    ctx.fill();

    if (validDests.has(idx)) {
      ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
      ctx.fill();
      ctx.strokeStyle = "rgba(125, 211, 252, 0.85)";
      ctx.lineWidth = 2.5;
      ctx.stroke();

      const dotY = isTop ? MARGIN + PT_H - 18 : H - MARGIN - PT_H + 18;
      ctx.beginPath();
      ctx.arc(x, dotY, 6, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(125, 211, 252, 0.92)";
      ctx.fill();
    } else if (selectedOrigin === idx) {
      ctx.fillStyle = "rgba(250, 204, 21, 0.22)";
      ctx.fill();
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 3;
      ctx.stroke();
    } else if (selectedOrigin === null && validOrigins.has(idx)) {
      const hintY = isTop ? MARGIN + PT_H + 10 : H - MARGIN - PT_H - 10;
      ctx.beginPath();
      ctx.arc(x, hintY, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(125, 211, 252, 0.55)";
      ctx.fill();
    }

    ctx.fillStyle = "rgba(255,255,255,0.6)";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(String(idx + 1), x, isTop ? MARGIN - 6 : H - MARGIN + 15);
  }

  // Highlight tray if bear-off is a valid destination
  if (validDests.has("tray")) {
    ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
    ctx.fillRect(trayLeft, MARGIN, TRAY_W - 6, H - MARGIN * 2);
    ctx.strokeStyle = "#7dd3fc";
    ctx.lineWidth = 3;
    ctx.strokeRect(trayLeft, MARGIN, TRAY_W - 6, H - MARGIN * 2);
  }

  if (!gameState && !reviewState) return;

  const activeFrame = reviewState ? reviewState.data.analysis.frames[reviewState.frameIndex] : null;
  const activeTurn = activeFrame ? activeFrame.board.turn : gameState.turn;
  const activeIsOver = activeFrame ? activeFrame.is_final : gameState.is_over;
  const preview = animOverlay
    ? animOverlay.board
    : activeFrame
    ? activeFrame.board
    : computePreviewBoard(gameState, pendingSteps);

  // Draw checkers on points
  for (let idx = 0; idx < 24; idx++) {
    const val = preview.points[idx];
    if (val === 0) continue;
    const isWhite = val > 0;
    const count = Math.abs(val);
    const { x, isTop } = getPointGeometry(idx);
    const visible = Math.min(count, 5);
    const step = count > 5 ? 34 : CHECKER_R * 2 - 2;

    for (let k = 0; k < visible; k++) {
      const y = isTop
        ? MARGIN + CHECKER_R + 4 + k * step
        : H - MARGIN - CHECKER_R - 4 - k * step;
      const isTopSelected = !animOverlay && selectedOrigin === idx && k === visible - 1;
      drawChecker(
        x,
        y,
        isWhite,
        k === visible - 1 && count > 5 ? count : null,
        isTopSelected
      );
    }
  }

  // Draw bar checkers
  const barX = getBarX();
  for (let k = 0; k < Math.min(preview.bar[0], 5); k++) {
    const isTopSel =
      !animOverlay &&
      selectedOrigin === "bar" &&
      activeTurn === "white" &&
      k === Math.min(preview.bar[0], 5) - 1;
    drawChecker(
      barX,
      H / 2 - 34 - k * 34,
      true,
      k === 4 && preview.bar[0] > 5 ? preview.bar[0] : null,
      isTopSel
    );
  }
  for (let k = 0; k < Math.min(preview.bar[1], 5); k++) {
    const isTopSel =
      !animOverlay &&
      selectedOrigin === "bar" &&
      activeTurn === "black" &&
      k === Math.min(preview.bar[1], 5) - 1;
    drawChecker(
      barX,
      H / 2 + 34 + k * 34,
      false,
      k === 4 && preview.bar[1] > 5 ? preview.bar[1] : null,
      isTopSel
    );
  }

  // Mandatory prison indicator on the bar
  const activeIdx = activeTurn === "white" ? 0 : 1;
  const activeOnBar = preview.bar[activeIdx] > 0;
  if (!animOverlay && !reviewState && activeOnBar && !activeIsOver) {
    ctx.save();
    ctx.fillStyle = "rgba(245, 158, 11, 0.14)";
    ctx.fillRect(barLeft + 2, MARGIN + 2, BAR_W - 4, H - MARGIN * 2 - 4);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 3;
    ctx.strokeRect(barLeft + 2, MARGIN + 2, BAR_W - 4, H - MARGIN * 2 - 4);

    ctx.fillStyle = "#f59e0b";
    ctx.font = "bold 9px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("PRISON", barX, H / 2 + 3);
    ctx.restore();
  } else if (!animOverlay && (selectedOrigin === "bar" || (selectedOrigin === null && validOrigins.has("bar")))) {
    ctx.strokeStyle = selectedOrigin === "bar" ? "#facc15" : "rgba(125, 211, 252, 0.7)";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(barLeft + 2, MARGIN + 2, BAR_W - 4, H - MARGIN * 2 - 4);
  }

  // Draw borne-off stacks in tray
  const trayX = getTrayX() + 3;
  drawBorneOffStack(trayX, MARGIN + 12, preview.borne_off[1], false, 1);
  drawBorneOffStack(trayX, H - MARGIN - 12, preview.borne_off[0], true, -1);

  // Draw flying animated checker if active
  if (animOverlay && animOverlay.flying) {
    drawChecker(animOverlay.flying.x, animOverlay.flying.y, animOverlay.flying.isWhite, null, true);
  }

  if (!animOverlay && reviewState && activeFrame) {
    if (activeFrame.played_move && activeFrame.played_move.moves.length > 0) {
      drawPreviewArrows(activeFrame.played_move.moves, activeFrame.player, "#f59e0b");
    }
    if (hoveredTurn && hoveredTurn.moves.length > 0) {
      drawPreviewArrows(hoveredTurn.moves, activeFrame.player, "#38bdf8");
    }
    return;
  }

  if (!animOverlay && showLastTurnArrows && gameState.last_turn && gameState.last_turn.moves.length > 0) {
    drawPreviewArrows(gameState.last_turn.moves, gameState.last_turn.player, "#f59e0b");
  }

  if (!animOverlay && hoveredTurn && hoveredTurn.moves.length > 0) {
    drawPreviewArrows(hoveredTurn.moves, gameState.turn, "#38bdf8");
  }
}

function drawChecker(x, y, isWhite, countLabel, isSelected = false) {
  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
  ctx.shadowBlur = 4;
  ctx.shadowOffsetY = 2;

  ctx.beginPath();
  ctx.arc(x, y, CHECKER_R, 0, Math.PI * 2);
  ctx.fillStyle = isWhite ? "#f8fafc" : "#151a24";
  ctx.fill();

  ctx.shadowColor = "transparent";
  ctx.lineWidth = isSelected ? 3.5 : 2.5;
  ctx.strokeStyle = isSelected ? "#facc15" : isWhite ? "#1e293b" : "#94a3b8";
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(x, y, CHECKER_R - 5, 0, Math.PI * 2);
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = isWhite ? "rgba(15, 23, 42, 0.22)" : "rgba(255, 255, 255, 0.18)";
  ctx.stroke();

  if (countLabel !== null) {
    ctx.fillStyle = isWhite ? "#0f172a" : "#f8fafc";
    ctx.font = "bold 13px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(countLabel), x, y);
  }
  ctx.restore();
}

function drawBorneOffStack(x, startY, count, isWhite, dir) {
  for (let i = 0; i < count; i++) {
    const y = startY + dir * (i * 12 + 6);
    ctx.fillStyle = isWhite ? "#f8fafc" : "#151a24";
    ctx.strokeStyle = isWhite ? "#1e293b" : "#94a3b8";
    ctx.lineWidth = 1.5;
    ctx.fillRect(x - 20, y - 5, 40, 9);
    ctx.strokeRect(x - 20, y - 5, 40, 9);
  }
}

function coordForLocation(loc, isOrigin, playerColor) {
  if (loc === null) {
    if (isOrigin) {
      const y = playerColor === "white" ? H / 2 - 40 : H / 2 + 40;
      return { x: getBarX(), y };
    }
    const y = playerColor === "white" ? H - MARGIN - 50 : MARGIN + 50;
    return { x: getTrayX() + 3, y };
  }
  const { x, isTop } = getPointGeometry(loc);
  const y = isTop ? MARGIN + 70 : H - MARGIN - 70;
  return { x, y };
}

function drawPreviewArrows(moves, playerColor, defaultColor) {
  ctx.save();
  moves.forEach((m, i) => {
    const from = coordForLocation(m.from_point, true, playerColor);
    const to = coordForLocation(m.to_point, false, playerColor);
    const color = m.hit ? "#ef4444" : defaultColor;

    ctx.strokeStyle = color;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();

    const angle = Math.atan2(to.y - from.y, to.x - from.x);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(to.x, to.y);
    ctx.lineTo(to.x - 12 * Math.cos(angle - 0.4), to.y - 12 * Math.sin(angle - 0.4));
    ctx.lineTo(to.x - 12 * Math.cos(angle + 0.4), to.y - 12 * Math.sin(angle + 0.4));
    ctx.closePath();
    ctx.fill();

    const mx = (from.x + to.x) / 2;
    const my = (from.y + to.y) / 2;
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(mx, my, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(i + 1), mx, my);
  });
  ctx.restore();
}

function renderDice(dice, rolling = false) {
  const diceBox = document.getElementById("diceBox");
  diceBox.innerHTML = "";
  if (dice) {
    dice.forEach((d) => {
      const el = document.createElement("div");
      el.className = rolling ? "die die-rolling" : "die";
      el.textContent = String(d);
      diceBox.appendChild(el);
    });
  } else {
    const span = document.createElement("span");
    span.className = "dice-placeholder";
    span.textContent = gameState && gameState.is_over ? "Partie terminée" : "Lancez les dés pour jouer";
    diceBox.appendChild(span);
  }
}

async function animateDiceRoll(finalDice) {
  animating = true;
  renderUI();
  for (let i = 0; i < 4; i++) {
    const fake = [1 + Math.floor(Math.random() * 6), 1 + Math.floor(Math.random() * 6)];
    renderDice(fake, true);
    await sleep(55);
  }
  renderDice(finalDice, true);
  animating = false;
}

async function animateMoveSequence(startBoard, playerColor, moves, durationPerHop = 175) {
  if (!moves || moves.length === 0) return;
  animating = true;
  const isWhite = playerColor === "white";
  const sign = isWhite ? 1 : -1;
  const pIdx = isWhite ? 0 : 1;
  let current = {
    points: [...startBoard.points],
    bar: [...startBoard.bar],
    borne_off: [...startBoard.borne_off],
  };

  for (const m of moves) {
    const fromPt = getCheckerCenterCoord(current, m.from_point, isWhite, false);
    const toPt = getCheckerCenterCoord(current, m.to_point, isWhite, true);

    // Remove 1 checker from origin while flying
    const midBoard = {
      points: [...current.points],
      bar: [...current.bar],
      borne_off: [...current.borne_off],
    };
    if (m.from_point === null) {
      midBoard.bar[pIdx] -= 1;
    } else {
      midBoard.points[m.from_point] -= sign;
    }

    await new Promise((resolve) => {
      const t0 = performance.now();
      function frame(now) {
        const raw = Math.min(1, (now - t0) / durationPerHop);
        const t = 1 - Math.pow(1 - raw, 3); // ease-out cubic
        const x = fromPt.x + (toPt.x - fromPt.x) * t;
        const y = fromPt.y + (toPt.y - fromPt.y) * t;
        animOverlay = { board: midBoard, flying: { x, y, isWhite } };
        drawBoard();
        if (raw < 1) {
          requestAnimationFrame(frame);
        } else {
          resolve();
        }
      }
      requestAnimationFrame(frame);
    });

    current = applySingleMoveToBoard(current, playerColor, m);
  }

  animOverlay = null;
  animating = false;
  drawBoard();
}

function renderUI() {
  if (reviewState) {
    renderReviewUI();
    return;
  }
  document.getElementById("reviewControls").classList.add("hidden");
  document.getElementById("reviewSummary").classList.add("hidden");
  document.getElementById("playActionBar").classList.remove("hidden");
  document.getElementById("sidePanelTitle").textContent = "Coups légaux";

  if (!gameState) return;

  document.getElementById("whitePips").textContent = `${gameState.pip_counts.white} pips`;
  document.getElementById("blackPips").textContent = `${gameState.pip_counts.black} pips`;
  document.getElementById("whiteOff").textContent = `Off: ${gameState.borne_off[0]}`;
  document.getElementById("blackOff").textContent = `Off: ${gameState.borne_off[1]}`;

  document.getElementById("whitePill").classList.toggle("active", gameState.turn === "white" && !gameState.is_over);
  document.getElementById("blackPill").classList.toggle("active", gameState.turn === "black" && !gameState.is_over);

  const banner = document.getElementById("turnBanner");
  if (gameState.is_over && gameState.outcome) {
    const w = gameState.outcome.winner === "white" ? "Blancs" : "Noirs";
    const type =
      gameState.outcome.points === 3
        ? "Backgammon (3 pts)"
        : gameState.outcome.points === 2
        ? "Gammon (2 pts)"
        : "Normal (1 pt)";
    banner.textContent = `Victoire ${w} — ${type}`;
    stopAutoPlay();
  } else {
    const who = gameState.turn === "white" ? "Blancs" : "Noirs";
    const kind = gameState.is_bot_turn ? (botBusy ? "(Bot réfléchit...)" : "(Bot)") : "(Humain)";
    banner.textContent = `Tour ${gameState.turn_count + 1} · ${who} ${kind}`;
  }

  if (!animating) {
    renderDice(gameState.dice, false);
  }

  const lastMoveBar = document.getElementById("lastMoveBar");
  if (gameState.last_turn) {
    const pName = gameState.last_turn.player === "white" ? "Blancs" : "Noirs";
    const dStr = gameState.last_turn.dice ? `[${gameState.last_turn.dice.join(", ")}]` : "";
    lastMoveBar.textContent = `Dernier tour (${pName} ${dStr}) : ${gameState.last_turn.label}`;
    lastMoveBar.classList.remove("hidden");
  } else {
    lastMoveBar.classList.add("hidden");
  }

  // Live evaluation bar
  const evalWrap = document.getElementById("evalBarWrap");
  if (gameState.eval) {
    const pct = Math.max(0, Math.min(100, gameState.eval.white_win_pct));
    const eqSign = gameState.eval.white_equity >= 0 ? "+" : "";
    document.getElementById("evalBarWhite").style.width = `${pct}%`;
    document.getElementById("evalLabel").textContent =
      `Éval IA : Blancs ${pct.toFixed(1)}% (eq ${eqSign}${gameState.eval.white_equity.toFixed(2)})`;
    evalWrap.classList.remove("hidden");
  } else {
    evalWrap.classList.add("hidden");
  }

  // Chess.com-style move analysis feedback for human turns
  const analysisBar = document.getElementById("analysisBar");
  if (gameState.last_analysis) {
    const a = gameState.last_analysis;
    analysisBar.className = `analysis-bar ${a.grade}`;
    if (a.grade === "best") {
      analysisBar.textContent = `Analyse : ${a.label} (${a.played_label})`;
    } else {
      analysisBar.textContent =
        `Analyse : ${a.label} (-${a.equity_loss.toFixed(2)} eq) · Joué : ${a.played_label} · Meilleur : ${a.best_move_label}`;
    }
  } else {
    analysisBar.className = "analysis-bar hidden";
  }

  const busy = botBusy || animating;
  document.getElementById("rollBtn").disabled =
    busy || gameState.is_over || gameState.dice !== null || gameState.is_bot_turn;
  document.getElementById("confirmTurnBtn").disabled =
    busy || readyTurnIndex === null || gameState.is_bot_turn || gameState.is_over;
  document.getElementById("undoStepBtn").disabled =
    busy || (pendingSteps.length === 0 && readyTurnIndex === null);
  document.getElementById("botStepBtn").disabled = busy || gameState.is_over || !gameState.is_bot_turn;

  // Prison / normal hint
  const hintEl = document.getElementById("boardHint");
  const preview = computePreviewBoard(gameState, pendingSteps);
  const pIdx = gameState.turn === "white" ? 0 : 1;
  const allTurns = gameState.legal_turns || [];

  if (!gameState.is_over && !gameState.is_bot_turn && gameState.dice && readyTurnIndex !== null) {
    hintEl.classList.remove("hint-prison");
    hintEl.textContent =
      "Coup prêt : cliquez sur « Confirmer le coup » (ou Entrée) pour valider, ou « Annuler coup » pour modifier.";
  } else if (!gameState.is_over && !gameState.is_bot_turn && gameState.dice && preview.bar[pIdx] > 0) {
    hintEl.classList.add("hint-prison");
    const isPass = allTurns.length === 1 && allTurns[0].moves.length === 0;
    hintEl.textContent = isPass
      ? "Pion en prison bloqué : aucun coup possible, cliquez sur PASS."
      : "Pion en prison : vous devez d'abord le sortir sur une case en surbrillance.";
  } else {
    hintEl.classList.remove("hint-prison");
    hintEl.textContent =
      "Cliquez sur un pion de départ puis sur sa destination (simple ou cumulée), ou choisissez un coup ci-dessous.";
  }

  // Filter legal turns by pendingSteps + selectedOrigin
  let filtered = getMatchingTurns(allTurns, pendingSteps);
  if (selectedOrigin !== null) {
    const originVal = selectedOrigin === "bar" ? null : selectedOrigin;
    filtered = filtered.filter((t) => {
      const rem = getRemainingMovesForTurn(t, pendingSteps);
      return rem && rem.some((m) => m.from_point === originVal);
    });
  }

  const filterBadge = document.getElementById("filterBadge");
  if (selectedOrigin !== null || pendingSteps.length > 0) {
    filterBadge.classList.remove("hidden");
    const parts = [];
    if (pendingSteps.length > 0) parts.push(`${pendingSteps.length} coup(s) posé(s)`);
    if (selectedOrigin !== null) {
      parts.push(selectedOrigin === "bar" ? "Départ: Prison" : `Départ: Point ${selectedOrigin + 1}`);
    }
    document.getElementById("filterLabel").textContent = parts.join(" · ");
  } else {
    filterBadge.classList.add("hidden");
  }

  document.getElementById("legalCount").textContent = String(filtered.length);
  const list = document.getElementById("legalList");
  list.innerHTML = "";

  filtered.forEach((turn) => {
    const btn = document.createElement("button");
    btn.className = "legal-item";
    btn.textContent = turn.label;
    btn.disabled = busy || gameState.is_bot_turn || gameState.is_over;
    btn.addEventListener("mouseenter", () => {
      hoveredTurn = turn;
      drawBoard();
    });
    btn.addEventListener("mouseleave", () => {
      hoveredTurn = null;
      drawBoard();
    });
    btn.addEventListener("click", () => {
      if (busy || gameState.is_bot_turn || gameState.is_over) return;
      hoveredTurn = null;
      selectedOrigin = null;
      pendingSteps = [...turn.moves];
      readyTurnIndex = turn.index;
      renderUI();
    });
    list.appendChild(btn);
  });

  drawBoard();
}

async function refreshState() {
  gameState = await api("/api/state");
  autoSelectBarIfNeeded();
  renderUI();
}

async function runBotTurnWithCooldown() {
  if (!gameState || !gameState.is_bot_turn || gameState.is_over || botBusy) return;
  botBusy = true;
  renderUI();
  try {
    await sleep(420);
    if (!gameState || gameState.is_over || !gameState.is_bot_turn) return;
    gameState = await api("/api/roll", "POST");
    showLastTurnArrows = false;
    await animateDiceRoll(gameState.dice);
    renderUI();

    await sleep(650);
    if (!gameState || gameState.is_over || !gameState.is_bot_turn) return;
    const prevBoard = {
      points: [...gameState.points],
      bar: [...gameState.bar],
      borne_off: [...gameState.borne_off],
    };
    const nextState = await api("/api/move", "POST", { bot_step: true });
    if (nextState.last_turn && nextState.last_turn.moves.length > 0) {
      await animateMoveSequence(prevBoard, nextState.last_turn.player, nextState.last_turn.moves, 185);
    }
    gameState = nextState;
    showLastTurnArrows = true;
    autoSelectBarIfNeeded();
    renderUI();
  } finally {
    botBusy = false;
    renderUI();
  }
}

async function playHumanTurn(turnIndex, animateFromList = false) {
  if (botBusy || animating) return;
  const prevBoard = {
    points: [...gameState.points],
    bar: [...gameState.bar],
    borne_off: [...gameState.borne_off],
  };
  const chosenTurn = (gameState.legal_turns || []).find((t) => t.index === turnIndex);
  const playerColor = gameState.turn;

  hoveredTurn = null;
  selectedOrigin = null;
  pendingSteps = [];
  readyTurnIndex = null;
  showLastTurnArrows = false;

  if (animateFromList && chosenTurn && chosenTurn.moves.length > 0) {
    await animateMoveSequence(prevBoard, playerColor, chosenTurn.moves, 150);
  }

  gameState = await api("/api/move", "POST", { turn_index: turnIndex });
  renderUI();

  if (gameState.is_bot_turn && !gameState.is_over && !autoPlayTimer) {
    await runBotTurnWithCooldown();
  }
}

// Interactive click-to-move directly on Canvas (supports single & combined multi-die chains)
canvas.addEventListener("click", async (e) => {
  if (reviewState || botBusy || animating || !gameState || !gameState.dice || gameState.is_bot_turn || gameState.is_over) {
    return;
  }

  const rect = canvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * W;
  const y = ((e.clientY - rect.top) / rect.height) * H;

  let clickedTarget = undefined; // "bar" | "tray" | 0..23
  const barLeft = MARGIN + 6 * PT_W;
  const trayLeft = W - MARGIN - TRAY_W + 6;

  if (x >= trayLeft) {
    clickedTarget = "tray";
  } else if (x >= barLeft && x <= barLeft + BAR_W) {
    clickedTarget = "bar";
  } else {
    for (let idx = 0; idx < 24; idx++) {
      const geo = getPointGeometry(idx);
      const inX = Math.abs(x - geo.x) <= PT_W / 2;
      const inY = geo.isTop
        ? y >= MARGIN && y <= MARGIN + PT_H + 16
        : y >= H - MARGIN - PT_H - 16 && y <= H - MARGIN;
      if (inX && inY) {
        clickedTarget = idx;
        break;
      }
    }
  }

  if (clickedTarget === undefined) {
    selectedOrigin = null;
    autoSelectBarIfNeeded();
    renderUI();
    return;
  }

  const chains = getAvailableMoveChains();

  // 1. If an origin is selected, check if clickedTarget is a valid destination (single or chained!)
  if (selectedOrigin !== null) {
    const originVal = selectedOrigin === "bar" ? null : selectedOrigin;
    const destVal = clickedTarget === "tray" ? null : clickedTarget === "bar" ? undefined : clickedTarget;

    if (destVal !== undefined) {
      const chosenChain = chains.find((c) => c.origin === originVal && c.dest === destVal);
      if (chosenChain) {
        const previewBefore = computePreviewBoard(gameState, pendingSteps);
        const turnPlayer = gameState.turn;
        selectedOrigin = null;
        await animateMoveSequence(previewBefore, turnPlayer, chosenChain.steps, 155);

        pendingSteps.push(...chosenChain.steps);
        const matching = getMatchingTurns(gameState.legal_turns || [], pendingSteps);
        const completed = matching.find((t) => t.moves.length === pendingSteps.length);
        if (completed) {
          readyTurnIndex = completed.index;
          renderUI();
        } else {
          readyTurnIndex = null;
          autoSelectBarIfNeeded();
          renderUI();
        }
        return;
      }
    }
  }

  // 2. Otherwise select clickedTarget if it has legal moves
  if (clickedTarget !== "tray") {
    const originVal = clickedTarget === "bar" ? null : clickedTarget;
    if (chains.some((c) => c.origin === originVal)) {
      selectedOrigin = selectedOrigin === clickedTarget ? null : clickedTarget;
      if (selectedOrigin === null) autoSelectBarIfNeeded();
      renderUI();
      return;
    }
  }

  selectedOrigin = null;
  autoSelectBarIfNeeded();
  renderUI();
});

document.getElementById("confirmTurnBtn").addEventListener("click", () => {
  if (botBusy || animating || readyTurnIndex === null) return;
  playHumanTurn(readyTurnIndex, false);
});

document.getElementById("undoStepBtn").addEventListener("click", () => {
  if (botBusy || animating || (pendingSteps.length === 0 && readyTurnIndex === null)) return;
  if (pendingSteps.length > 0) {
    pendingSteps.pop();
  }
  readyTurnIndex = null;
  selectedOrigin = null;
  autoSelectBarIfNeeded();
  renderUI();
});

document.getElementById("clearFilterBtn").addEventListener("click", () => {
  if (botBusy || animating) return;
  selectedOrigin = null;
  pendingSteps = [];
  readyTurnIndex = null;
  autoSelectBarIfNeeded();
  renderUI();
});

document.getElementById("newGameBtn").addEventListener("click", async () => {
  reviewState = null;
  stopAutoPlay();
  botBusy = false;
  animating = false;
  animOverlay = null;
  selectedOrigin = null;
  pendingSteps = [];
  readyTurnIndex = null;
  hoveredTurn = null;
  showLastTurnArrows = false;
  const mode = document.getElementById("modeSelect").value;
  const white_agent = document.getElementById("whiteAgent").value;
  const black_agent = document.getElementById("blackAgent").value;
  const seed = parseInt(document.getElementById("seedInput").value || "42", 10);
  gameState = await api("/api/new-game", "POST", { mode, white_agent, black_agent, seed });
  renderUI();
});

document.getElementById("rollBtn").addEventListener("click", async () => {
  if (botBusy || animating) return;
  showLastTurnArrows = false;
  selectedOrigin = null;
  pendingSteps = [];
  readyTurnIndex = null;
  gameState = await api("/api/roll", "POST");
  await animateDiceRoll(gameState.dice);
  const turns = gameState.legal_turns || [];
  if (turns.length === 1 && turns[0].moves.length === 0) {
    readyTurnIndex = turns[0].index;
  }
  autoSelectBarIfNeeded();
  renderUI();
});

document.getElementById("botStepBtn").addEventListener("click", async () => {
  if (botBusy || animating) return;
  const prevBoard = {
    points: [...gameState.points],
    bar: [...gameState.bar],
    borne_off: [...gameState.borne_off],
  };
  const nextState = await api("/api/move", "POST", { bot_step: true });
  if (nextState.last_turn && nextState.last_turn.moves.length > 0) {
    await animateMoveSequence(prevBoard, nextState.last_turn.player, nextState.last_turn.moves, 165);
  }
  gameState = nextState;
  showLastTurnArrows = true;
  autoSelectBarIfNeeded();
  renderUI();
});

function stopAutoPlay() {
  if (autoPlayTimer) {
    clearTimeout(autoPlayTimer);
    autoPlayTimer = null;
  }
  const btn = document.getElementById("autoPlayBtn");
  btn.textContent = "Auto-Play: OFF";
  btn.classList.remove("running");
}

async function autoPlayLoop() {
  if (!autoPlayTimer) return;
  if (!gameState || gameState.is_over || !gameState.is_bot_turn) {
    stopAutoPlay();
    return;
  }
  gameState = await api("/api/move", "POST", { bot_step: true });
  showLastTurnArrows = true;
  renderUI();
  if (!gameState.is_over && gameState.is_bot_turn) {
    const delay = parseInt(document.getElementById("speedSlider").value, 10);
    autoPlayTimer = setTimeout(autoPlayLoop, delay);
  } else {
    stopAutoPlay();
  }
}

document.getElementById("autoPlayBtn").addEventListener("click", () => {
  if (autoPlayTimer) {
    stopAutoPlay();
  } else {
    const btn = document.getElementById("autoPlayBtn");
    btn.textContent = "Auto-Play: ON";
    btn.classList.add("running");
    autoPlayTimer = setTimeout(autoPlayLoop, 50);
  }
});

// JSON Modal
const jsonDialog = document.getElementById("jsonDialog");
const jsonTextarea = document.getElementById("jsonTextarea");
const jsonError = document.getElementById("jsonError");

async function loadExportIntoModal() {
  jsonError.textContent = "";
  cachedExport = await api("/api/export");
  jsonTextarea.value = activeJsonTab === "position" ? cachedExport.position_json : cachedExport.game_json;
}

document.getElementById("jsonModalBtn").addEventListener("click", async () => {
  await loadExportIntoModal();
  jsonDialog.showModal();
});

document.getElementById("closeModalBtn").addEventListener("click", () => jsonDialog.close());

document.getElementById("tabPosition").addEventListener("click", () => {
  activeJsonTab = "position";
  document.getElementById("tabPosition").classList.add("active");
  document.getElementById("tabGame").classList.remove("active");
  jsonTextarea.value = cachedExport.position_json;
});

document.getElementById("tabGame").addEventListener("click", () => {
  activeJsonTab = "game";
  document.getElementById("tabGame").classList.add("active");
  document.getElementById("tabPosition").classList.remove("active");
  jsonTextarea.value = cachedExport.game_json;
});

document.getElementById("refreshExportBtn").addEventListener("click", loadExportIntoModal);

document.getElementById("copyJsonBtn").addEventListener("click", async () => {
  await navigator.clipboard.writeText(jsonTextarea.value);
});

document.getElementById("importJsonBtn").addEventListener("click", async () => {
  jsonError.textContent = "";
  try {
    const seed = parseInt(document.getElementById("seedInput").value || "42", 10);
    selectedOrigin = null;
    pendingSteps = [];
    showLastTurnArrows = false;
    gameState = await api("/api/import", "POST", {
      kind: activeJsonTab,
      payload: jsonTextarea.value,
      seed,
    });
    autoSelectBarIfNeeded();
    renderUI();
    jsonDialog.close();
  } catch (err) {
    jsonError.textContent = err.message;
  }
});

refreshState();

// ==================== History & Post-Game 2-Ply Review ====================

function drawEvalGraph() {
  const gCanvas = document.getElementById("evalGraphCanvas");
  const gCtx = gCanvas.getContext("2d");
  const gw = gCanvas.width;
  const gh = gCanvas.height;
  gCtx.clearRect(0, 0, gw, gh);

  if (!reviewState) return;
  const frames = reviewState.data.analysis.frames;
  if (frames.length === 0) return;

  // Midline (50%)
  gCtx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  gCtx.lineWidth = 1;
  gCtx.beginPath();
  gCtx.moveTo(0, gh / 2);
  gCtx.lineTo(gw, gh / 2);
  gCtx.stroke();

  const stepX = frames.length > 1 ? gw / (frames.length - 1) : gw;

  // Filled area for White's winning percentage
  gCtx.beginPath();
  gCtx.moveTo(0, gh);
  frames.forEach((f, idx) => {
    const x = idx * stepX;
    const pct = f.eval ? f.eval.white_win_pct : 50.0;
    const y = gh - (Math.max(0, Math.min(100, pct)) / 100.0) * gh;
    gCtx.lineTo(x, y);
  });
  gCtx.lineTo((frames.length - 1) * stepX, gh);
  gCtx.closePath();
  gCtx.fillStyle = "rgba(248, 250, 252, 0.16)";
  gCtx.fill();

  // Curve stroke
  gCtx.beginPath();
  frames.forEach((f, idx) => {
    const x = idx * stepX;
    const pct = f.eval ? f.eval.white_win_pct : 50.0;
    const y = gh - (Math.max(0, Math.min(100, pct)) / 100.0) * gh;
    if (idx === 0) gCtx.moveTo(x, y);
    else gCtx.lineTo(x, y);
  });
  gCtx.strokeStyle = "#f8fafc";
  gCtx.lineWidth = 2;
  gCtx.stroke();

  // Blunder / inaccuracy markers
  frames.forEach((f, idx) => {
    if (!f.played_move || !f.eval) return;
    const grade = f.played_move.grade;
    if (grade !== "blunder" && grade !== "inaccuracy") return;
    const x = idx * stepX;
    const y = gh - (Math.max(0, Math.min(100, f.eval.white_win_pct)) / 100.0) * gh;
    gCtx.beginPath();
    gCtx.arc(x, y, 4, 0, Math.PI * 2);
    gCtx.fillStyle = grade === "blunder" ? "#ef4444" : "#f59e0b";
    gCtx.fill();
  });

  // Current frame vertical cursor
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

function renderReviewSummary(data) {
  const box = document.getElementById("reviewSummary");
  const summary = data.analysis.summary;
  box.innerHTML = "";
  [
    { key: "white", label: `Blancs (${data.white_agent})` },
    { key: "black", label: `Noirs (${data.black_agent})` },
  ].forEach(({ key, label }) => {
    const s = summary[key];
    const acc = s.accuracy_pct !== null ? `${s.accuracy_pct.toFixed(1)}%` : "N/A";
    const luckVal = s.total_luck;
    const hasLuck = luckVal !== null && luckVal !== undefined;
    const luckStr = hasLuck ? `${luckVal >= 0 ? "+" : ""}${luckVal.toFixed(2)} eq` : "N/A";
    const luckCls = !hasLuck ? "luck-neutral" : luckVal >= 0 ? "luck-pos" : "luck-neg";
    const card = document.createElement("div");
    card.className = "summary-card";
    card.innerHTML = `
      <div class="summary-card-head">
        <span>${label}</span>
        <span class="accuracy-pill">Précision : ${acc}</span>
      </div>
      <div class="summary-counts">
        <span>Perte moy: -${s.avg_equity_loss.toFixed(3)} eq</span>
        <span>· Chance tot.: <span class="${luckCls}">${luckStr}</span></span>
        <span>· Meilleurs: ${s.best}</span>
        <span>· Impréc.: ${s.inaccuracy}</span>
        <span>· Blunders: ${s.blunder}</span>
      </div>
    `;
    box.appendChild(card);
  });

  const lw = summary.white.total_luck;
  const lb = summary.black.total_luck;
  if (lw !== null && lw !== undefined && lb !== null && lb !== undefined) {
    const net = lw - lb;
    const absNet = Math.abs(net);
    const verdict = luckVerdict(absNet);
    const who = absNet < 0.25 ? "" : net > 0 ? "Blancs " : "Noirs ";
    const netStr = `${net >= 0 ? "+" : ""}${net.toFixed(2)} eq`;
    const gCard = document.createElement("div");
    gCard.className = "luck-global-card";
    gCard.innerHTML = `
      <span><strong>Chance globale :</strong> ${who}${verdict} (${netStr})</span>
      <span class="history-sub">Blancs ${lw >= 0 ? "+" : ""}${lw.toFixed(2)} eq · Noirs ${lb >= 0 ? "+" : ""}${lb.toFixed(2)} eq</span>
    `;
    box.appendChild(gCard);
  }
}

function renderReviewUI() {
  const { data, frameIndex } = reviewState;
  const frames = data.analysis.frames;
  const frame = frames[frameIndex];

  document.getElementById("reviewControls").classList.remove("hidden");
  document.getElementById("reviewSummary").classList.remove("hidden");
  document.getElementById("playActionBar").classList.add("hidden");
  document.getElementById("lastMoveBar").classList.add("hidden");
  document.getElementById("filterBadge").classList.add("hidden");
  document.getElementById("sidePanelTitle").textContent = `Top coups (${data.analysis.ply}-ply)`;

  document.getElementById("reviewTitle").textContent =
    `Revue : ${data.white_agent} vs ${data.black_agent}`;
  document.getElementById("revCounter").textContent = `${frameIndex + 1} / ${frames.length}`;
  const slider = document.getElementById("reviewSlider");
  slider.max = String(Math.max(0, frames.length - 1));
  slider.value = String(frameIndex);

  document.getElementById("whitePips").textContent = `${frame.board.pip_counts.white} pips`;
  document.getElementById("blackPips").textContent = `${frame.board.pip_counts.black} pips`;
  document.getElementById("whiteOff").textContent = `Off: ${frame.board.borne_off[0]}`;
  document.getElementById("blackOff").textContent = `Off: ${frame.board.borne_off[1]}`;
  document.getElementById("whitePill").classList.toggle("active", frame.board.turn === "white" && !frame.is_final);
  document.getElementById("blackPill").classList.toggle("active", frame.board.turn === "black" && !frame.is_final);

  const banner = document.getElementById("turnBanner");
  if (frame.is_final) {
    if (data.outcome) {
      const w = data.outcome.winner === "white" ? "Blancs" : "Noirs";
      banner.textContent = `Fin de partie · Victoire ${w} (${data.outcome.points} pt${data.outcome.points > 1 ? "s" : ""})`;
    } else {
      banner.textContent = "Position finale enregistrée";
    }
  } else {
    const who = frame.player === "white" ? "Blancs" : "Noirs";
    const luckPart =
      frame.luck !== null && frame.luck !== undefined
        ? ` · Chance ${frame.luck >= 0 ? "+" : ""}${frame.luck.toFixed(2)}`
        : "";
    banner.textContent = `Tour ${frame.turn_number} · ${who} [${frame.dice.join(", ")}]${luckPart}`;
  }

  const evalWrap = document.getElementById("evalBarWrap");
  if (frame.eval) {
    const pct = Math.max(0, Math.min(100, frame.eval.white_win_pct));
    const eqSign = frame.eval.white_equity >= 0 ? "+" : "";
    document.getElementById("evalBarWhite").style.width = `${pct}%`;
    document.getElementById("evalLabel").textContent =
      `Éval IA : Blancs ${pct.toFixed(1)}% (eq ${eqSign}${frame.eval.white_equity.toFixed(2)})`;
    evalWrap.classList.remove("hidden");
  } else {
    evalWrap.classList.add("hidden");
  }

  const analysisBar = document.getElementById("analysisBar");
  if (frame.played_move && frame.played_move.grade) {
    const pm = frame.played_move;
    analysisBar.className = `analysis-bar ${pm.grade}`;
    const eqSign = pm.equity >= 0 ? "+" : "";
    analysisBar.textContent =
      `Coup joué (#${pm.rank}) : ${pm.label} · ${pm.grade_label} (-${pm.equity_loss.toFixed(2)} eq, val ${eqSign}${pm.equity.toFixed(2)})`;
  } else if (frame.played_move) {
    analysisBar.className = "analysis-bar good";
    analysisBar.textContent = `Coup joué : ${frame.played_move.label}`;
  } else {
    analysisBar.className = "analysis-bar hidden";
  }

  const hintEl = document.getElementById("boardHint");
  hintEl.classList.remove("hint-prison");
  hintEl.textContent =
    "Flèches ambre = coup joué. Survolez un coup du classement pour voir l'alternative en bleu.";

  const topMoves = frame.top_moves || [];
  document.getElementById("legalCount").textContent = String(topMoves.length);
  const list = document.getElementById("legalList");
  list.innerHTML = "";

  topMoves.forEach((tm) => {
    const row = document.createElement("div");
    row.className = tm.is_played ? "top-move-item is-played" : "top-move-item";
    const eqSign = tm.equity >= 0 ? "+" : "";
    const lossStr = tm.equity_loss > 0 ? `(-${tm.equity_loss.toFixed(2)})` : "(best)";
    row.innerHTML = `
      <span>#${tm.rank} ${tm.label} ${tm.is_played ? '<span class="played-tag">Joué</span>' : ""}</span>
      <span>${eqSign}${tm.equity.toFixed(2)} ${lossStr}</span>
    `;
    row.addEventListener("mouseenter", () => {
      hoveredTurn = { moves: tm.moves };
      drawBoard();
    });
    row.addEventListener("mouseleave", () => {
      hoveredTurn = null;
      drawBoard();
    });
    list.appendChild(row);
  });

  drawEvalGraph();
  drawBoard();
}

function setReviewFrame(idx) {
  if (!reviewState) return;
  const maxIdx = reviewState.data.analysis.frames.length - 1;
  reviewState.frameIndex = Math.max(0, Math.min(maxIdx, idx));
  hoveredTurn = null;
  renderUI();
}

document.getElementById("exitReviewBtn").addEventListener("click", () => {
  reviewState = null;
  hoveredTurn = null;
  renderUI();
});
document.getElementById("revFirstBtn").addEventListener("click", () => setReviewFrame(0));
document.getElementById("revPrevBtn").addEventListener("click", () => setReviewFrame(reviewState.frameIndex - 1));
document.getElementById("revNextBtn").addEventListener("click", () => setReviewFrame(reviewState.frameIndex + 1));
document.getElementById("revLastBtn").addEventListener("click", () => setReviewFrame(999999));
document.getElementById("reviewSlider").addEventListener("input", (e) => {
  setReviewFrame(parseInt(e.target.value, 10));
});

document.getElementById("evalGraphCanvas").addEventListener("click", (e) => {
  if (!reviewState) return;
  const rect = e.target.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const maxIdx = reviewState.data.analysis.frames.length - 1;
  setReviewFrame(Math.round(ratio * maxIdx));
});

window.addEventListener("keydown", (e) => {
  if (!reviewState) {
    if (e.key === "Enter" && !botBusy && !animating && readyTurnIndex !== null) {
      playHumanTurn(readyTurnIndex, false);
    }
    return;
  }
  if (e.key === "ArrowLeft") setReviewFrame(reviewState.frameIndex - 1);
  if (e.key === "ArrowRight") setReviewFrame(reviewState.frameIndex + 1);
});

document.getElementById("saveGameBtn").addEventListener("click", async () => {
  const btn = document.getElementById("saveGameBtn");
  await api("/api/games/save", "POST");
  const orig = btn.textContent;
  btn.textContent = "Sauvegardé ✓";
  setTimeout(() => {
    btn.textContent = orig;
  }, 1500);
});

const historyDialog = document.getElementById("historyDialog");

async function loadHistoryModal() {
  const statusEl = document.getElementById("historyStatus");
  const listEl = document.getElementById("historyList");
  statusEl.textContent = "Chargement...";
  listEl.innerHTML = "";

  const res = await api("/api/games");
  const games = res.games || [];
  if (games.length === 0) {
    statusEl.textContent = "Aucune partie enregistrée pour l'instant.";
    return;
  }
  statusEl.textContent = `${games.length} partie(s) sauvegardée(s).`;

  games.forEach((g) => {
    const row = document.createElement("div");
    row.className = "history-row";
    const outStr = g.outcome
      ? `${g.outcome.winner === "white" ? "Blancs" : "Noirs"} (${g.outcome.points} pt${g.outcome.points > 1 ? "s" : ""})`
      : "En cours";
    const badge = g.has_analysis ? " · Analysée ✓" : "";
    let luckNote = "";
    if (g.has_analysis && g.luck && g.luck.white !== null && g.luck.black !== null) {
      const lw = `${g.luck.white >= 0 ? "+" : ""}${g.luck.white.toFixed(2)}`;
      const lb = `${g.luck.black >= 0 ? "+" : ""}${g.luck.black.toFixed(2)}`;
      luckNote = ` · Chance B:${lw} / N:${lb}`;
    }
    row.innerHTML = `
      <div class="history-meta">
        <strong>${g.white_agent} vs ${g.black_agent} — ${outStr}</strong>
        <span class="history-sub">${g.created_at} · ${g.turn_count} tours${badge}${luckNote}</span>
      </div>
      <div class="history-actions"></div>
    `;
    const actions = row.querySelector(".history-actions");

    const revBtn = document.createElement("button");
    revBtn.className = "btn primary";
    revBtn.textContent = g.has_analysis ? "Revoir" : "Analyser (2-ply)";
    revBtn.addEventListener("click", async () => {
      revBtn.disabled = true;
      revBtn.textContent = "Analyse...";
      try {
        const data = await api(`/api/games/${g.id}/review`);
        reviewState = { data, frameIndex: 0 };
        hoveredTurn = null;
        renderReviewSummary(data);
        historyDialog.close();
        renderUI();
      } finally {
        revBtn.disabled = false;
      }
    });

    const delBtn = document.createElement("button");
    delBtn.className = "btn";
    delBtn.textContent = "Supprimer";
    delBtn.addEventListener("click", async () => {
      await api(`/api/games/${g.id}`, "DELETE");
      await loadHistoryModal();
    });

    actions.appendChild(revBtn);
    actions.appendChild(delBtn);
    listEl.appendChild(row);
  });
}

document.getElementById("historyBtn").addEventListener("click", async () => {
  historyDialog.showModal();
  await loadHistoryModal();
});

document.getElementById("closeHistoryBtn").addEventListener("click", () => historyDialog.close());
