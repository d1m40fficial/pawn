import { PawnModel, encodeFen, uciToIndex } from './model.js';

let model = null;

self.onmessage = async (event) => {
  const msg = event.data;

  if (msg.type === 'load') {
    try {
      model = await PawnModel.load(msg.url, (value) => {
        self.postMessage({ type: 'progress', value });
      });
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({ type: 'ready-error', message: String(err && err.message ? err.message : err) });
    }
    return;
  }

  if (msg.type === 'eval') {
    if (!model) {
      self.postMessage({ type: 'eval-error', id: msg.id, message: 'Модель ещё не загружена' });
      return;
    }
    try {
      const enc = encodeFen(msg.fen);
      const { policy, value } = model.forward(enc.pieces, enc.castle, enc.ep);
      const scores = msg.moves.map((m) => policy[uciToIndex(m.from + m.to, enc.flip)]);
      self.postMessage({ type: 'eval-result', id: msg.id, scores, value, flip: enc.flip });
    } catch (err) {
      self.postMessage({ type: 'eval-error', id: msg.id, message: String(err && err.message ? err.message : err) });
    }
  }
};
