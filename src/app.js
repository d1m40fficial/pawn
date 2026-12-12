import { Chess } from 'chess.js';

const GLYPH = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };
const PIECE_NAME = { k: 'король', q: 'ферзь', r: 'ладья', b: 'слон', n: 'конь', p: 'пешка' };
const FILES = 'abcdefgh';
const LEVELS = {
  1: {
    tag: 'лёгкий',
    note: 'Модель чаще выбирает не лучший ход и иногда ходит почти случайно.',
    temp: 1.5,
    noise: 0.2,
  },
  2: {
    tag: 'средний',
    note: 'Модель ошибается заметно чаще, но обычно сохраняет план.',
    temp: 0.7,
    noise: 0.05,
  },
  3: {
    tag: 'полная сила',
    note: 'Модель всегда выбирает свой лучший ход — без ослабления.',
    temp: 0,
    noise: 0,
  },
};

const $ = (id) => document.getElementById(id);
const boardEl = $('board');
const statusEl = $('status');
const statusText = $('statusText');
const movesEl = $('moves');
const undoBtn = $('undo');
const engineBadge = $('engineBadge');
const loader = $('loader');
const loadBar = $('loadBar');
const loadPct = $('loadPct');
const evalWhite = $('evalWhite');
const evalText = $('evalText');
const levelNote = $('levelNote');
const levelTag = $('levelTag');
const moveCount = $('moveCount');
const turnHint = $('turnHint');
const thinkingEl = $('thinking');

const state = {
  game: new Chess(),
  player: 'w',
  whiteBottom: true,
  level: 3,
  selected: null,
  thinking: false,
  ready: false,
  error: null,
  generation: 0,
  posCounts: new Map(),
  lastEvalWhite: null,
  lastMove: null,
  worker: null,
  pending: new Map(),
  requestId: 0,
};

function fenKey(fen) {
  return fen.split(' ').slice(0, 4).join(' ');
}

function bumpPosition(fen) {
  const key = fenKey(fen);
  state.posCounts.set(key, (state.posCounts.get(key) || 0) + 1);
}

function rebuildPositions() {
  const replay = new Chess();
  const counts = new Map([[fenKey(replay.fen()), 1]]);
  for (const move of state.game.history({ verbose: true })) {
    replay.move({ from: move.from, to: move.to, promotion: move.promotion });
    const key = fenKey(replay.fen());
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  state.posCounts = counts;
}

function plural(n, one, few, many) {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 10 || mod100 >= 20)) return few;
  return many;
}

function resultText() {
  const game = state.game;
  if (game.isCheckmate()) {
    const winner = game.turn() === 'w' ? 'b' : 'w';
    return winner === state.player ? 'Мат — вы победили!' : 'Мат — Pawn победил';
  }
  if (game.isStalemate()) return 'Пат — ничья';
  if (game.isThreefoldRepetition()) return 'Ничья — троекратное повторение';
  if (game.isInsufficientMaterial()) return 'Ничья — недостаточно материала';
  if (game.isDrawByFiftyMoves()) return 'Ничья — правило 50 ходов';
  if (game.isDraw()) return 'Ничья';
  return '';
}

function canPlay() {
  return state.ready && !state.thinking && !state.game.isGameOver() && state.game.turn() === state.player;
}

function modelMoves() {
  return state.game
    .moves({ verbose: true })
    .filter((m) => !m.promotion || m.promotion === 'q')
    .map((m) => ({ from: m.from, to: m.to, promotion: m.promotion }));
}

function findPlayerMove(from, to) {
  return (
    state.game
      .moves({ square: from, verbose: true })
      .find((m) => m.to === to && (!m.promotion || m.promotion === 'q')) || null
  );
}

function chooseMove(moves, scores, value, level) {
  let candidates = moves.map((move, i) => ({ move, score: scores[i] }));
  if (value > 0.6) {
    const fresh = candidates.filter((c) => {
      state.game.move({ from: c.move.from, to: c.move.to, promotion: c.move.promotion });
      const key = fenKey(state.game.fen());
      state.game.undo();
      return (state.posCounts.get(key) || 0) < 1;
    });
    if (fresh.length) candidates = fresh;
  }
  if (!candidates.length) return null;

  const cfg = LEVELS[level] || LEVELS[3];
  if (cfg.temp <= 0 || candidates.length === 1) {
    return candidates.reduce((best, c) => (c.score > best.score ? c : best)).move;
  }

  const max = Math.max(...candidates.map((c) => c.score));
  const weights = candidates.map((c) => Math.exp((c.score - max) / cfg.temp));
  let sum = weights.reduce((a, b) => a + b, 0);
  let probs = weights.map((w) => w / sum);
  if (cfg.noise > 0) {
    probs = probs.map((p) => (1 - cfg.noise) * p + cfg.noise / candidates.length);
  }
  let r = Math.random();
  for (let i = 0; i < candidates.length; i++) {
    r -= probs[i];
    if (r <= 0) return candidates[i].move;
  }
  return candidates[candidates.length - 1].move;
}

function requestEval(fen, moves) {
  return new Promise((resolve, reject) => {
    if (!state.worker) {
      reject(new Error('worker недоступен'));
      return;
    }
    const id = ++state.requestId;
    state.pending.set(id, { resolve, reject });
    state.worker.postMessage({ type: 'eval', id, fen, moves });
  });
}

function scheduleModelMove() {
  if (!state.ready || state.thinking || state.game.isGameOver() || state.game.turn() === state.player) return;

  const generation = state.generation;
  const fen = state.game.fen();
  const moves = modelMoves();
  const level = state.level;
  const started = performance.now();
  if (!moves.length) {
    state.error = 'Нет доступных ходов';
    render();
    return;
  }

  state.thinking = true;
  state.selected = null;
  render();

  requestEval(fen, moves)
    .then((result) => {
      if (generation !== state.generation) return;
      const delay = Math.max(0, 240 - (performance.now() - started));
      window.setTimeout(() => {
        if (generation !== state.generation) return;
        const move = chooseMove(moves, result.scores, result.value, level) || moves[Math.floor(Math.random() * moves.length)];
        if (move) {
          const played = state.game.move({ from: move.from, to: move.to, promotion: move.promotion });
          if (played) {
            state.lastMove = played;
            bumpPosition(state.game.fen());
          }
        }
        state.lastEvalWhite = result.flip ? 1 - result.value : result.value;
        state.thinking = false;
        render();
      }, delay);
    })
    .catch((err) => {
      if (generation !== state.generation) return;
      state.thinking = false;
      state.error = `Ошибка модели: ${err.message || err}`;
      render();
    });
}

function playPlayerMove(move) {
  const played = state.game.move({ from: move.from, to: move.to, promotion: move.promotion });
  if (!played) return;
  state.lastMove = played;
  bumpPosition(state.game.fen());
  state.selected = null;
  render();
  if (!state.game.isGameOver()) scheduleModelMove();
}

function onSquare(square) {
  if (!canPlay()) return;
  const piece = state.game.get(square);

  if (state.selected) {
    if (square === state.selected) {
      state.selected = null;
      render();
      return;
    }
    const move = findPlayerMove(state.selected, square);
    if (move) {
      playPlayerMove(move);
      return;
    }
  }

  if (piece && piece.color === state.player) {
    state.selected = square;
    render();
  } else if (state.selected) {
    state.selected = null;
    render();
  }
}

function newGame(color = state.player) {
  state.generation++;
  state.player = color;
  state.whiteBottom = color === 'w';
  state.game = new Chess();
  state.error = null;
  state.selected = null;
  state.thinking = false;
  state.lastMove = null;
  state.lastEvalWhite = null;
  state.posCounts = new Map([[fenKey(state.game.fen()), 1]]);
  render();
  if (state.ready) {
    if (state.game.turn() !== state.player) {
      scheduleModelMove();
    } else {
      updateInitialEval();
    }
  }
}

function undoMove() {
  if (!state.ready || state.thinking || state.game.isCheckmate()) return;
  const history = state.game.history({ verbose: true });
  if (!history.some((m) => m.color === state.player)) return;

  state.generation++;
  do {
    state.game.undo();
    const h = state.game.history({ verbose: true });
    const last = h[h.length - 1];
    if (state.game.turn() === state.player && (!last || last.color !== state.player)) break;
  } while (state.game.history().length);

  state.selected = null;
  state.thinking = false;
  state.lastMove = state.game.history({ verbose: true }).at(-1) || null;
  state.lastEvalWhite = null;
  rebuildPositions();
  render();
}

function updateInitialEval() {
  const fen = state.game.fen();
  requestEval(fen, [])
    .then((result) => {
      if (state.game.fen() !== fen) return;
      state.lastEvalWhite = result.flip ? 1 - result.value : result.value;
      renderEval();
    })
    .catch(() => {});
}

function renderBoard() {
  const game = state.game;
  const whiteBottom = state.whiteBottom;
  const last = state.lastMove;
  const targets = new Map();
  if (state.selected) {
    for (const move of game.moves({ square: state.selected, verbose: true })) {
      targets.set(move.to, Boolean(game.get(move.to)));
    }
  }

  let checkSquare = null;
  if (game.inCheck()) {
    const king = game.findPiece({ type: 'k', color: game.turn() })[0];
    if (king) checkSquare = king;
  }

  const rows = [];
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const file = whiteBottom ? col : 7 - col;
      const rank = whiteBottom ? 7 - row : row;
      const square = FILES[file] + (rank + 1);
      const piece = game.get(square);
      const isDark = (file + rank) % 2 === 0;
      const classes = ['sq', isDark ? 'dark' : 'light'];

      if (last && (last.from === square || last.to === square)) classes.push('last');
      if (state.selected === square) classes.push('sel');
      if (targets.has(square)) {
        classes.push('target');
        if (targets.get(square)) classes.push('occ');
      }
      if (checkSquare === square) classes.push('check');

      const label = piece
        ? `${square}, ${piece.color === 'w' ? 'белый' : 'чёрный'} ${PIECE_NAME[piece.type]}`
        : `${square}, пусто`;

      let html = `<button type="button" class="${classes.join(' ')}" data-square="${square}" aria-label="${label}"${state.selected === square ? ' aria-pressed="true"' : ''}>`;
      if (piece) {
        html += `<span class="piece ${piece.color}" aria-hidden="true">${GLYPH[piece.type]}</span>`;
      }
      if (row === 7) html += `<span class="coord f" aria-hidden="true">${FILES[file]}</span>`;
      if (col === 0) html += `<span class="coord r" aria-hidden="true">${rank + 1}</span>`;
      html += '</button>';
      rows.push(html);
    }
  }
  boardEl.innerHTML = rows.join('');
  boardEl.classList.toggle('locked', !canPlay());
  boardEl.setAttribute('aria-label', `Шахматная доска. ${whiteBottom ? 'Белые' : 'Чёрные'} внизу`);
}

function renderEval() {
  const wp = state.lastEvalWhite;
  if (wp == null || !Number.isFinite(wp)) {
    evalWhite.style.width = '50%';
    evalText.textContent = '—';
    return;
  }
  const shown = Math.min(0.97, Math.max(0.03, wp));
  evalWhite.style.width = `${(shown * 100).toFixed(1)}%`;
  const white = Math.round(wp * 100);
  evalText.textContent = `Белые ${white}% · Чёрные ${100 - white}%`;
}

function renderMoves() {
  const history = state.game.history();
  if (!history.length) {
    movesEl.innerHTML = '<div class="moves-empty">Ходов пока нет</div>';
  } else {
    let html = '';
    for (let i = 0; i < history.length; i += 2) {
      const n = i / 2 + 1;
      const white = history[i];
      const black = history[i + 1];
      html += `<div class="move-row"><span class="move-num">${n}.</span>`;
      html += `<span class="san${i === history.length - 1 ? ' last' : ''}">${white}</span>`;
      html += `<span class="san${i + 1 === history.length - 1 ? ' last' : ''}">${black || ''}</span>`;
      html += '</div>';
    }
    movesEl.innerHTML = html;
  }
  movesEl.scrollTop = movesEl.scrollHeight;
  const count = history.length;
  moveCount.textContent = `${count} ${plural(count, 'ход', 'хода', 'ходов')}`;
}

function renderPanel() {
  const game = state.game;
  let cls = 'status';
  let text;

  if (state.error) {
    cls += ' over';
    text = state.error;
  } else if (!state.ready) {
    cls += ' thinking';
    text = 'Загрузка модели…';
  } else if (game.isGameOver()) {
    cls += ' over';
    text = resultText();
  } else if (state.thinking) {
    cls += ' thinking';
    text = 'Pawn думает…';
  } else if (game.turn() === state.player) {
    text = 'Ваш ход' + (game.inCheck() ? ' — шах!' : '');
  } else {
    cls += ' thinking';
    text = 'Ход Pawn';
  }

  statusEl.className = cls;
  statusText.textContent = text;
  thinkingEl.classList.toggle('active', state.thinking);

  if (game.isGameOver()) {
    turnHint.textContent = resultText();
  } else if (state.thinking) {
    turnHint.textContent = 'Pawn думает…';
  } else if (game.turn() === state.player) {
    turnHint.textContent = 'Ваш ход';
  } else {
    turnHint.textContent = 'Ход Pawn';
  }

  for (const btn of document.querySelectorAll('.level')) {
    const active = Number(btn.dataset.level) === state.level;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-checked', String(active));
  }
  levelTag.textContent = LEVELS[state.level].tag;
  levelNote.textContent = LEVELS[state.level].note;

  undoBtn.disabled =
    !state.ready ||
    state.thinking ||
    game.isCheckmate() ||
    !game.history({ verbose: true }).some((m) => m.color === state.player);
  renderMoves();
}

function render() {
  renderBoard();
  renderPanel();
  renderEval();
}

function setBadge(text, ready = false) {
  engineBadge.innerHTML = `<i></i> ${text}`;
  engineBadge.classList.toggle('ready', ready);
}

function showLoadError(message) {
  const text = message || 'Не удалось загрузить модель';
  loadBar.style.width = '100%';
  loadBar.classList.add('error');
  loadPct.textContent = 'Ошибка';
  loadPct.classList.add('error');
  $('loaderTitle').textContent = 'Модель не загрузилась';
  $('loaderSub').textContent = text;
  setBadge('ошибка');
  state.ready = false;
  state.error = text;
  render();
}

function initWorker() {
  const workerUrl = new URL('assets/worker.js', document.baseURI);
  const weightsUrl = new URL('assets/pawn-1m.safetensors.gz', document.baseURI).href;

  try {
    state.worker = new Worker(workerUrl.href);
  } catch (err) {
    showLoadError(err.message || String(err));
    return;
  }

  state.worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === 'progress') {
      const pct = Math.max(0, Math.min(1, msg.value));
      loadBar.style.width = `${(pct * 100).toFixed(0)}%`;
      loadPct.textContent = `${Math.round(pct * 100)}%`;
      if (pct >= 0.999) $('loaderSub').textContent = 'Распаковываем и проверяем веса…';
      return;
    }
    if (msg.type === 'ready') {
      state.ready = true;
      state.error = null;
      setBadge('готова', true);
      loadBar.style.width = '100%';
      loadPct.textContent = '100%';
      window.setTimeout(() => loader.classList.add('hidden'), 220);
      render();
      if (state.game.turn() !== state.player) {
        scheduleModelMove();
      } else {
        updateInitialEval();
      }
      return;
    }
    if (msg.type === 'ready-error') {
      showLoadError(msg.message);
      return;
    }
    if (msg.type === 'eval-result') {
      const pending = state.pending.get(msg.id);
      if (!pending) return;
      state.pending.delete(msg.id);
      pending.resolve(msg);
      return;
    }
    if (msg.type === 'eval-error') {
      const pending = state.pending.get(msg.id);
      if (!pending) return;
      state.pending.delete(msg.id);
      pending.reject(new Error(msg.message));
    }
  };

  state.worker.onerror = (event) => {
    showLoadError(event.message || 'Ошибка web worker');
  };

  state.worker.postMessage({ type: 'load', url: weightsUrl });
}

function wireUi() {
  boardEl.addEventListener('click', (event) => {
    const square = event.target.closest('.sq')?.dataset.square;
    if (square) onSquare(square);
  });

  $('levels').addEventListener('click', (event) => {
    const btn = event.target.closest('.level');
    if (!btn) return;
    state.level = Number(btn.dataset.level);
    render();
  });

  $('playWhite').addEventListener('click', () => newGame('w'));
  $('playBlack').addEventListener('click', () => newGame('b'));
  $('newGame').addEventListener('click', () => newGame(state.player));
  undoBtn.addEventListener('click', undoMove);
  $('flipBoard').addEventListener('click', () => {
    state.whiteBottom = !state.whiteBottom;
    state.selected = null;
    render();
  });

  document.addEventListener('keydown', (event) => {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
    if (event.key.toLowerCase() === 'u') undoMove();
    if (event.key.toLowerCase() === 'n') newGame(state.player);
  });

  const size = new URL('assets/pawn-1m.safetensors.gz', document.baseURI).href;
  fetch(size, { method: 'HEAD' })
    .then((r) => {
      if (!r.ok) return;
      const bytes = Number(r.headers.get('content-length')) || 0;
      if (bytes > 0) $('sizeInfo').textContent = `модель ${(bytes / 1024 / 1024).toFixed(1)} МБ в gzip`;
    })
    .catch(() => {});
}

function boot() {
  state.posCounts = new Map([[fenKey(state.game.fen()), 1]]);
  wireUi();
  render();
  initWorker();
}

boot();
