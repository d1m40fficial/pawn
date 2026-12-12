/* Pawn 1M — browser inference for the MLX model from github.com/d3xvn/pawn.
 * Weights are read directly from the original bf16 safetensors checkpoint.
 * All math is float32; the architecture follows pawn/model.py exactly.
 */

export const CONFIG = Object.freeze({
  dim: 96,
  layers: 8,
  heads: 4,
  mlpMult: 2,
  gabPool: 4,
  gabHidden: 32,
  gabTemplates: 16,
  policyDim: 32,
  valueDim: 8,
});

const D = CONFIG.dim;
const H = CONFIG.heads;
const HD = D / H;
const HID = Math.trunc(CONFIG.mlpMult * D);
const POOL = CONFIG.gabPool;
const GH = CONFIG.gabHidden;
const GT = CONFIG.gabTemplates;
const PD = CONFIG.policyDim;
const VD = CONFIG.valueDim;
const EPS = 1e-5;
const INV_SQRT2 = 0.7071067811865476;

function erf(x) {
  // Abramowitz & Stegun 7.1.26, max error 1.5e-7.
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t *
      Math.exp(-a * a);
  return sign * y;
}

function geluInPlace(a, n) {
  for (let i = 0; i < n; i++) {
    const x = a[i];
    a[i] = 0.5 * x * (1 + erf(x * INV_SQRT2));
  }
}

/* out[r, n] = sum_k x[r, k] * w[n, k] + b[n] */
function linear(x, xOff, rows, inDim, w, b, out, outOff, outDim) {
  for (let r = 0; r < rows; r++) {
    const xr = xOff + r * inDim;
    const or = outOff + r * outDim;
    for (let n = 0; n < outDim; n++) {
      let s = b ? b[n] : 0;
      const wr = n * inDim;
      for (let k = 0; k < inDim; k++) s += x[xr + k] * w[wr + k];
      out[or + n] = s;
    }
  }
}

function rmsnormInPlace(x, off, rows, dim, w) {
  for (let r = 0; r < rows; r++) {
    const o = off + r * dim;
    let ss = 0;
    for (let k = 0; k < dim; k++) {
      const v = x[o + k];
      ss += v * v;
    }
    const inv = 1 / Math.sqrt(ss / dim + EPS);
    for (let k = 0; k < dim; k++) x[o + k] *= inv * w[k];
  }
}

function layernormInPlace(x, off, rows, dim, w, b) {
  for (let r = 0; r < rows; r++) {
    const o = off + r * dim;
    let mean = 0;
    for (let k = 0; k < dim; k++) mean += x[o + k];
    mean /= dim;
    let variance = 0;
    for (let k = 0; k < dim; k++) {
      const d = x[o + k] - mean;
      variance += d * d;
    }
    const inv = 1 / Math.sqrt(variance / dim + EPS);
    for (let k = 0; k < dim; k++) x[o + k] = (x[o + k] - mean) * inv * w[k] + b[k];
  }
}

function parseSafetensors(buffer) {
  const dv = new DataView(buffer);
  const headerLen = Number(dv.getBigUint64(0, true));
  const headerText = new TextDecoder().decode(new Uint8Array(buffer, 8, headerLen));
  const header = JSON.parse(headerText);
  const base = 8 + headerLen;
  const tensors = Object.create(null);
  const tmpBuf = new ArrayBuffer(4);
  const tmpU32 = new Uint32Array(tmpBuf);
  const tmpF32 = new Float32Array(tmpBuf);

  for (const name of Object.keys(header)) {
    if (name === '__metadata__') continue;
    const info = header[name];
    const start = base + info.data_offsets[0];
    const count = info.shape.reduce((a, b) => a * b, 1);
    const out = new Float32Array(count);
    if (info.dtype === 'BF16') {
      for (let i = 0; i < count; i++) {
        tmpU32[0] = dv.getUint16(start + i * 2, true) << 16;
        out[i] = tmpF32[0];
      }
    } else if (info.dtype === 'F32') {
      for (let i = 0; i < count; i++) out[i] = dv.getFloat32(start + i * 4, true);
    } else {
      throw new Error(`Unsupported tensor dtype: ${info.dtype}`);
    }
    tensors[name] = out;
  }
  return tensors;
}

export class PawnModel {
  constructor(tensors) {
    this.t = tensors;
    this._alloc();
    this._validate();
  }

  static fromBuffer(buffer) {
    return new PawnModel(parseSafetensors(buffer));
  }

  static async load(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Не удалось загрузить веса: HTTP ${res.status}`);
    const total = Number(res.headers.get('content-length')) || 0;
    let buffer;
    if (res.body && total && onProgress) {
      const reader = res.body.getReader();
      const chunks = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        onProgress(received / total);
      }
      const merged = new Uint8Array(received);
      let off = 0;
      for (const chunk of chunks) {
        merged.set(chunk, off);
        off += chunk.length;
      }
      buffer = merged.buffer;
    } else {
      buffer = await res.arrayBuffer();
      onProgress?.(1);
    }

    // The checkpoint is shipped gzipped. Some hosts transparently decompress
    // .gz responses, so inspect the magic bytes instead of trusting the name.
    const magic = new Uint8Array(buffer, 0, 2);
    if (magic[0] === 0x1f && magic[1] === 0x8b) {
      if (typeof DecompressionStream === 'undefined') {
        throw new Error('Ваш браузер не поддерживает DecompressionStream');
      }
      const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
      buffer = await new Response(stream).arrayBuffer();
    }
    return PawnModel.fromBuffer(buffer);
  }

  _validate() {
    const need = ['piece.weight', 'square', 'castle.weight', 'ep.weight', 'norm.weight',
      'pq.weight', 'pq.bias', 'pk.weight', 'pk.bias', 'templates.weight', 'templates.bias',
      'v1.weight', 'v1.bias', 'v2.weight', 'v2.bias', 'v3.weight', 'v3.bias'];
    for (let i = 0; i < CONFIG.layers; i++) {
      for (const s of ['n1.weight', 'qkv.weight', 'qn.weight', 'kn.weight', 'proj.weight',
        'gab.compress.weight', 'gab.compress.bias', 'gab.norm1.weight', 'gab.norm1.bias',
        'gab.mix.weight', 'gab.mix.bias', 'gab.norm2.weight', 'gab.norm2.bias',
        'n2.weight', 'up.weight', 'down.weight']) need.push(`blocks.${i}.${s}`);
    }
    for (const name of need) {
      if (!this.t[name]) throw new Error(`В весах нет тензора ${name}`);
    }
  }

  _alloc() {
    const f = (n) => new Float32Array(n);
    this.b = {
      x: f(64 * D), y: f(64 * D), qkv: f(64 * 3 * D), att: f(64 * D), tmp: f(64 * 2 * HID),
      gabIn: f(64 * POOL), gab1: f(GH), gab2: f(H * GT), bias: f(H * 64 * 64),
      pq: f(64 * PD), pk: f(64 * PD), pol: f(64 * 64), v1: f(64 * VD),
      v2: f(64), v3: f(1),
    };
  }

  /** pieces: Uint8Array(64), castle: 0..15, ep: 0..8 */
  forward(pieces, castle, ep) {
    const t = this.t;
    const b = this.b;
    const x = b.x, y = b.y, qkv = b.qkv, att = b.att, tmp = b.tmp, bias = b.bias;

    const pw = t['piece.weight'], sw = t['square'];
    const cw = t['castle.weight'], ew = t['ep.weight'];
    for (let sq = 0; sq < 64; sq++) {
      const p = pieces[sq] * D;
      const o = sq * D;
      const c = castle * D;
      const e = ep * D;
      for (let d = 0; d < D; d++) x[o + d] = pw[p + d] + sw[o + d] + cw[c + d] + ew[e + d];
    }

    for (let layer = 0; layer < CONFIG.layers; layer++) {
      const p = `blocks.${layer}.`;
      y.set(x);
      rmsnormInPlace(y, 0, 64, D, t[p + 'n1.weight']);
      linear(y, 0, 64, D, t[p + 'qkv.weight'], null, qkv, 0, 3 * D);

      for (let sq = 0; sq < 64; sq++) {
        const o = sq * 3 * D;
        for (let h = 0; h < H; h++) {
          rmsnormInPlace(qkv, o + h * HD, 1, HD, t[p + 'qn.weight']);
          rmsnormInPlace(qkv, o + D + h * HD, 1, HD, t[p + 'kn.weight']);
        }
      }

      // Geometric attention bias, conditioned on the whole board.
      for (let sq = 0; sq < 64; sq++) {
        for (let g = 0; g < POOL; g++) {
          let s = 0;
          const o = sq * D + g * (D / POOL);
          for (let k = 0; k < D / POOL; k++) s += y[o + k];
          b.gabIn[sq * POOL + g] = s / (D / POOL);
        }
      }
      linear(b.gabIn, 0, 1, 64 * POOL, t[p + 'gab.compress.weight'], t[p + 'gab.compress.bias'], b.gab1, 0, GH);
      geluInPlace(b.gab1, GH);
      layernormInPlace(b.gab1, 0, 1, GH, t[p + 'gab.norm1.weight'], t[p + 'gab.norm1.bias']);
      linear(b.gab1, 0, 1, GH, t[p + 'gab.mix.weight'], t[p + 'gab.mix.bias'], b.gab2, 0, H * GT);
      geluInPlace(b.gab2, H * GT);
      for (let h = 0; h < H; h++) {
        layernormInPlace(b.gab2, h * GT, 1, GT, t[p + 'gab.norm2.weight'], t[p + 'gab.norm2.bias']);
      }
      const tw = t['templates.weight'], tb = t['templates.bias'];
      for (let h = 0; h < H; h++) {
        const zo = h * GT;
        const bo = h * 64 * 64;
        for (let o = 0; o < 64 * 64; o++) {
          let s = tb[o];
          const wo = o * GT;
          for (let k = 0; k < GT; k++) s += b.gab2[zo + k] * tw[wo + k];
          bias[bo + o] = s;
        }
      }

      // Full 64x64 attention per head.
      const scale = 1 / Math.sqrt(HD);
      for (let h = 0; h < H; h++) {
        const bo = h * 64 * 64;
        for (let i = 0; i < 64; i++) {
          const qo = i * 3 * D + h * HD;
          let max = -Infinity;
          for (let j = 0; j < 64; j++) {
            const ko = j * 3 * D + D + h * HD;
            let s = 0;
            for (let d = 0; d < HD; d++) s += qkv[qo + d] * qkv[ko + d];
            s = s * scale + bias[bo + i * 64 + j];
            bias[bo + i * 64 + j] = s;
            if (s > max) max = s;
          }
          let sum = 0;
          for (let j = 0; j < 64; j++) {
            const v = Math.exp(bias[bo + i * 64 + j] - max);
            bias[bo + i * 64 + j] = v;
            sum += v;
          }
          const inv = 1 / sum;
          const ao = i * D + h * HD;
          for (let d = 0; d < HD; d++) att[ao + d] = 0;
          for (let j = 0; j < 64; j++) {
            const w = bias[bo + i * 64 + j] * inv;
            const vo = j * 3 * D + 2 * D + h * HD;
            for (let d = 0; d < HD; d++) att[ao + d] += w * qkv[vo + d];
          }
        }
      }

      linear(att, 0, 64, D, t[p + 'proj.weight'], null, tmp, 0, D);
      for (let i = 0; i < 64 * D; i++) x[i] += tmp[i];

      y.set(x);
      rmsnormInPlace(y, 0, 64, D, t[p + 'n2.weight']);
      linear(y, 0, 64, D, t[p + 'up.weight'], null, tmp, 0, 2 * HID);
      for (let r = 0; r < 64; r++) {
        const o = r * 2 * HID;
        const dst = r * HID;
        for (let k = 0; k < HID; k++) {
          const g = tmp[o + k];
          tmp[dst + k] = (g / (1 + Math.exp(-g))) * tmp[o + HID + k];
        }
      }
      linear(tmp, 0, 64, HID, t[p + 'down.weight'], null, att, 0, D);
      for (let i = 0; i < 64 * D; i++) x[i] += att[i];
    }

    y.set(x);
    rmsnormInPlace(y, 0, 64, D, t['norm.weight']);
    linear(y, 0, 64, D, t['pq.weight'], t['pq.bias'], b.pq, 0, PD);
    linear(y, 0, 64, D, t['pk.weight'], t['pk.bias'], b.pk, 0, PD);

    const ps = 1 / Math.sqrt(PD);
    for (let i = 0; i < 64; i++) {
      for (let j = 0; j < 64; j++) {
        let s = 0;
        const io = i * PD, jo = j * PD;
        for (let d = 0; d < PD; d++) s += b.pq[io + d] * b.pk[jo + d];
        b.pol[i * 64 + j] = s * ps;
      }
    }

    linear(y, 0, 64, D, t['v1.weight'], t['v1.bias'], b.v1, 0, VD);
    geluInPlace(b.v1, 64 * VD);
    linear(b.v1, 0, 1, 64 * VD, t['v2.weight'], t['v2.bias'], b.v2, 0, 64);
    geluInPlace(b.v2, 64);
    linear(b.v2, 0, 1, 64, t['v3.weight'], t['v3.bias'], b.v3, 0, 1);

    return { policy: b.pol, value: 1 / (1 + Math.exp(-b.v3[0])) };
  }
}

/** Minimal FEN encoder, identical to pawn/board.py. Returns side-to-move perspective. */
export function encodeFen(fen) {
  const parts = fen.split(' ');
  const placement = parts[0];
  const flip = parts[1] === 'b';
  const pieces = new Uint8Array(64);
  let rank = 7;
  let file = 0;
  for (const ch of placement) {
    if (ch === '/') {
      rank--;
      file = 0;
    } else if (ch >= '1' && ch <= '9') {
      file += Number(ch);
    } else {
      const white = ch === ch.toUpperCase();
      const p = ch.toUpperCase();
      const own = white !== flip;
      const type = 'PNBRQK'.indexOf(p) + 1;
      let sq = rank * 8 + file;
      if (flip) sq ^= 56;
      pieces[sq] = own ? type : type + 6;
      file++;
    }
  }
  let castle = 0;
  const rights = parts[2];
  if (rights && rights !== '-') {
    const ownK = flip ? 'k' : 'K';
    const ownQ = flip ? 'q' : 'Q';
    const oppK = flip ? 'K' : 'k';
    const oppQ = flip ? 'Q' : 'q';
    castle =
      (rights.includes(ownK) ? 1 : 0) |
      (rights.includes(ownQ) ? 2 : 0) |
      (rights.includes(oppK) ? 4 : 0) |
      (rights.includes(oppQ) ? 8 : 0);
  }
  const epText = parts[3];
  const ep = !epText || epText === '-' ? 0 : epText.charCodeAt(0) - 97 + 1;
  return { pieces, castle, ep, flip };
}

/** a1=0 .. h8=63; mirrored for Black, exactly as in pawn/board.py. */
export function uciToIndex(uci, flip) {
  let from = uci.charCodeAt(0) - 97 + 8 * (uci.charCodeAt(1) - 49);
  let to = uci.charCodeAt(2) - 97 + 8 * (uci.charCodeAt(3) - 49);
  if (flip) {
    from ^= 56;
    to ^= 56;
  }
  return from * 64 + to;
}
