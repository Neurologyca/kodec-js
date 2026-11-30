/*! @neurologyca/kodec 5.1.0 | (c) Neurologyca Technologies Ltd. | SPDX-License-Identifier: LicenseRef-Neurologyca-SDK-1.0 | https://devlab.neurologyca.com/legal/sdk-license/1.0/ */
export const VERSION = '5.1.0';

const VISION_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
const WASM_URL   = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const FACE_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';

const TARGET_FPS  = 30;
const N_BS        = 52;
const N_FACE_LM   = 478;
const N_HAND_LM   = 21;
const N_POSE_LM   = 33;
const N_MEL       = 80;
const N_MFCC      = 40;
const AUDIO_BLOCK = 872;


export const FRAME_SIZE = 10240;
export const KPN_WIRE_VERSION = 5;
const RESERVED_BYTES = 1384;
const PAYLOAD_END    = FRAME_SIZE - 4 - RESERVED_BYTES;

const MODEL_UNKNOWN = 0, MODEL_OFF = 1, MODEL_ON = 2;

const DELEGATE_UNKNOWN = 0, DELEGATE_CPU = 1, DELEGATE_GPU = 2;
const CAPTURE_UNKNOWN  = 0, CAPTURE_MSTP = 1, CAPTURE_RVFC = 2;
const FPS_ESCALA = 100, FPS_MAX_X100 = 65535;
const U16_MAX = 65535;
const VENTANA_CALIDAD_MS = 1000;
const VENTANAS_BASE = 5;
const ESPERA_VETO_PROVISIONAL_MS = 3000;

const _SIN_DETECCION = Object.freeze({});

function _avanzaUnMicro(antes, ahora) {
  const a = antes * 1000, b = ahora * 1000;
  return Math.floor(b) > Math.floor(a) && Math.round(b) > Math.round(a);
}
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function _urlAbsoluta(u) {
  if (typeof URL !== 'undefined' && u instanceof URL) return u.href;
  if (u && typeof u === 'object') {
    const r = { ...u };
    for (const k of ['wasm', 'mjs']) if (k in r) r[k] = _urlAbsoluta(r[k]);
    return r;
  }
  if (typeof u !== 'string' || !u) return u;
  const base = globalThis.location?.href;
  if (!base) return u;
  try { return new URL(u, base).href; } catch { return u; }
}

const _UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
function _asUuid(value) {
  if (value == null) return null;
  const s = String(value);
  if (_UUID_RE.test(s)) return s.toLowerCase();
  console.warn(`[kodec] options.sessionId ignored: not UUID-shaped (${s.length} characters, `
             + `starts with "${s.slice(0, 4)}"). One will be generated instead. The full value is `
             + 'deliberately not printed: this guard exists so an identifier carrying personal data '
             + 'does not end up in telemetry, and the console is telemetry.');
  return null;
}

const STALL_CHECK_MS   = 1000;
const STALL_TIMEOUT_MS = 3000;

const AUDIO_START_TIMEOUT_MS = 3000;

const AQ_UNKNOWN = 0, AQ_OFF = 1, AQ_ON = 2;

const AUDIO_WORKLET_SRC = `
'use strict';

function _hannWin(N) {
  const w = new Float32Array(N);
  for (let i = 0; i < N; i++) w[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (N - 1)));
  return w;
}

function _bitRev(N) {
  const log2N = Math.log2(N) | 0;
  const rev = new Uint32Array(N);
  for (let i = 0; i < N; i++) {
    let x = i, r = 0;
    for (let b = 0; b < log2N; b++) { r = (r << 1) | (x & 1); x >>= 1; }
    rev[i] = r;
  }
  return rev;
}

function _fft(re, im, br) {
  const N = re.length;
  for (let i = 0; i < N; i++) {
    if (br[i] > i) {
      let t;
      t = re[i]; re[i] = re[br[i]]; re[br[i]] = t;
      t = im[i]; im[i] = im[br[i]]; im[br[i]] = t;
    }
  }
  for (let s = 1; s < N; s <<= 1) {
    const m = s << 1;
    const ang = -Math.PI / s;
    const wr0 = Math.cos(ang), wi0 = Math.sin(ang);
    for (let k = 0; k < N; k += m) {
      let wr = 1, wi = 0;
      for (let j = 0; j < s; j++) {
        const u = k + j, v = k + j + s;
        const tr = wr * re[v] - wi * im[v];
        const ti = wr * im[v] + wi * re[v];
        re[v] = re[u] - tr; im[v] = im[u] - ti;
        re[u] = re[u] + tr; im[u] = im[u] + ti;
        const nwr = wr * wr0 - wi * wi0;
        wi = wr * wi0 + wi * wr0; wr = nwr;
      }
    }
  }
}

function _buildMelFB(M, N, sr, fLow, fHigh) {
  const hz2mel = f => 2595 * Math.log10(1 + f / 700);
  const mel2hz = m => 700 * (Math.pow(10, m / 2595) - 1);
  const mLow = hz2mel(fLow), mHigh = hz2mel(fHigh);
  const hzPts = new Float32Array(M + 2);
  for (let i = 0; i <= M + 1; i++) hzPts[i] = mel2hz(mLow + i * (mHigh - mLow) / (M + 1));
  const bins = new Uint16Array(M + 2);
  for (let i = 0; i <= M + 1; i++) bins[i] = Math.round(hzPts[i] * (N + 1) / sr);
  const fb = [];
  for (let m = 0; m < M; m++) {
    const row = [];
    const lo = bins[m], ctr = bins[m + 1], hi = bins[m + 2];
    for (let k = lo; k <= hi && k < (N >> 1); k++) {
      const w = k < ctr
        ? (ctr > lo ? (k - lo) / (ctr - lo) : 0)
        : (hi  > ctr ? (hi - k) / (hi - ctr) : 0);
      if (w > 0) { row.push(k); row.push(w); }
    }
    fb.push(row);
  }
  return fb;
}

function _buildDCT(nC, nB) {
  const m = new Float32Array(nC * nB);
  for (let n = 0; n < nC; n++) {
    const sc = n === 0 ? Math.sqrt(1 / nB) : Math.sqrt(2 / nB);
    for (let k = 0; k < nB; k++) m[n * nB + k] = sc * Math.cos(Math.PI * n * (k + 0.5) / nB);
  }
  return m;
}

function _yin(buf, sr) {
  const N = buf.length;
  const tauMax = Math.min(N >> 1, Math.floor(sr / 60));
  const tauMin = Math.max(2, Math.floor(sr / 500));
  const d  = new Float32Array(tauMax + 1);
  const dn = new Float32Array(tauMax + 1);
  for (let tau = 1; tau <= tauMax; tau++) {
    let s = 0;
    for (let j = 0; j + tau < N; j++) { const diff = buf[j] - buf[j + tau]; s += diff * diff; }
    d[tau] = s;
  }
  dn[0] = 1;
  let cum = 0;
  for (let tau = 1; tau <= tauMax; tau++) {
    cum += d[tau];
    dn[tau] = cum > 0 ? d[tau] * tau / cum : 1;
  }
  let tau0 = -1;
  for (let tau = tauMin; tau <= tauMax; tau++) {
    if (dn[tau] < 0.15) {
      while (tau + 1 <= tauMax && dn[tau + 1] < dn[tau]) tau++;
      tau0 = tau; break;
    }
  }
  if (tau0 < 0) return { f0: 0, voiced: 0, hnr: -40, aperiodicity: 0, shimmer: 0 };
  let t = tau0;
  if (tau0 > 1 && tau0 < tauMax) {
    const a = dn[tau0 - 1], b = dn[tau0], c = dn[tau0 + 1];
    const denom = 2 * b - c - a;
    if (Math.abs(denom) > 1e-10) t = tau0 + (c - a) / (2 * denom);
    if (t < tauMin || t > tauMax) t = tau0;
  }
  const f0 = sr / t;
  let r0 = 0, rT = 0;
  for (let j = 0; j + tau0 < N; j++) { r0 += buf[j] * buf[j]; rT += buf[j] * buf[j + tau0]; }
  const ratio = r0 > 0 ? Math.min(1 - 1e-6, rT / r0) : 0;
  const hnr = ratio > 0 ? 10 * Math.log10(ratio / (1 - ratio)) : -40;
  const p = Math.round(t);
  const nc = Math.floor(N / p) - 1;
  let shimmer = 0;
  if (nc > 2) {
    const amps = new Float32Array(nc);
    for (let c = 0; c < nc; c++) {
      let mx = 0;
      for (let j = c * p, end = Math.min(j + p, N); j < end; j++) { const v = Math.abs(buf[j]); if (v > mx) mx = v; }
      amps[c] = mx;
    }
    let sa = 0, ma = 0;
    for (let c = 0; c < nc; c++) ma += amps[c];
    ma /= nc;
    for (let c = 1; c < nc; c++) sa += Math.abs(amps[c] - amps[c - 1]);
    shimmer = ma > 1e-6 ? sa / (nc - 1) / ma : 0;
  }
  return { f0: +f0.toFixed(2), voiced: 1, hnr: +hnr.toFixed(2), aperiodicity: +dn[tau0].toFixed(5), shimmer: +shimmer.toFixed(5) };
}

function _spectral(magSq, sr, N, prevMagSq) {
  const half = magSq.length;
  const binHz = sr / N;
  let totPow = 0, cNum = 0;
  for (let i = 1; i < half; i++) { totPow += magSq[i]; cNum += i * binHz * magSq[i]; }
  const centroid = totPow > 0 ? cNum / totPow : 0;
  let sNum = 0;
  for (let i = 1; i < half; i++) { const df = i * binHz - centroid; sNum += df * df * magSq[i]; }
  const spread = totPow > 0 ? Math.sqrt(sNum / totPow) : 0;
  const tgt = 0.85 * totPow;
  let cum = 0, rolloff = 0;
  if (totPow > 0) {
    for (let i = 1; i < half; i++) { cum += magSq[i]; if (cum >= tgt) { rolloff = i * binHz; break; } }
  }
  let flux = 0, fluxValid = false;
  if (prevMagSq) {
    fluxValid = true;
    for (let i = 0; i < half; i++) { const d = Math.sqrt(magSq[i]) - Math.sqrt(prevMagSq[i]); if (d > 0) flux += d; }
    flux /= half;
  }
  let gSum = 0;
  for (let i = 1; i < half; i++) gSum += Math.log(Math.sqrt(magSq[i]) + 1e-12);
  let aSum = 0;
  for (let i = 1; i < half; i++) aSum += Math.sqrt(magSq[i]);
  const arith = (half - 1) > 0 ? aSum / (half - 1) : 0;
  const flatness = arith > 0 ? Math.min(1, Math.exp(gSum / (half - 1)) / arith) : 0;
  return {
    centroid: +centroid.toFixed(1), spread:    +spread.toFixed(1),
    rolloff:  +rolloff.toFixed(1),  flux:       +flux.toFixed(5),
    flatness: +flatness.toFixed(5), fluxValid
  };
}

function _formants(buf, sr) {
  const N = buf.length, p = 14;
  const y = new Float32Array(N);
  y[0] = buf[0] * (0.54 - 0.46 * Math.cos(0));
  for (let i = 1; i < N; i++) y[i] = (buf[i] - 0.97 * buf[i - 1]) * (0.54 - 0.46 * Math.cos(2 * Math.PI * i / (N - 1)));
  const R = new Float64Array(p + 1);
  for (let k = 0; k <= p; k++) for (let n = 0; n + k < N; n++) R[k] += y[n] * y[n + k];
  if (R[0] < 1e-12) return { f1: 0, f2: 0, f3: 0, bw1: 0, bw2: 0 };
  const a = new Float64Array(p + 1), tmp = new Float64Array(p + 1);
  let err = R[0];
  let earlyExit = false;
  for (let i = 1; i <= p && err > 0; i++) {
    let lam = R[i];
    for (let j = 1; j < i; j++) lam += a[j] * R[i - j];
    const k = -lam / err;
    if (Math.abs(k) >= 1) { earlyExit = true; break; }
    for (let j = 1; j < i; j++) tmp[j] = a[j] + k * a[i - j];
    tmp[i] = k;
    for (let j = 1; j <= i; j++) a[j] = tmp[j];
    err *= (1 - k * k);
  }
  if (earlyExit) return { f1: 0, f2: 0, f3: 0, bw1: 0, bw2: 0 };
  const nPts = 512;
  const spec = new Float32Array(nPts);
  for (let i = 0; i < nPts; i++) {
    const w = Math.PI * i / nPts;
    let re = 1, im = 0;
    for (let k = 1; k <= p; k++) { re += a[k] * Math.cos(k * w); im -= a[k] * Math.sin(k * w); }
    spec[i] = 1 / (re * re + im * im + 1e-12);
  }
  const fmts = [];
  for (let i = 2; i < nPts - 2 && fmts.length < 3; i++) {
    const f = i * sr / (2 * nPts);
    if (f < 200 || f > 4000) continue;
    if (spec[i] > spec[i-1] && spec[i] > spec[i+1] && spec[i] > spec[i-2] && spec[i] > spec[i+2]) {
      const half = spec[i] * 0.5;
      let lo = i, hi = i;
      while (lo > 0    && spec[lo] > half) lo--;
      while (hi < nPts - 1 && spec[hi] > half) hi++;
      fmts.push({ f, bw: Math.max(50, (hi - lo) * sr / (2 * nPts)) });
    }
  }
  fmts.sort((x, y) => x.f - y.f);
  return {
    f1:  +(fmts[0]?.f  ?? 0).toFixed(1), f2:  +(fmts[1]?.f  ?? 0).toFixed(1),
    f3:  +(fmts[2]?.f  ?? 0).toFixed(1), bw1: +(fmts[0]?.bw ?? 0).toFixed(1),
    bw2: +(fmts[1]?.bw ?? 0).toFixed(1)
  };
}


class KodecAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    const sr = sampleRate, N = 2048;
    this._sr  = sr; this._N = N;
    this._buf = new Float32Array(N);
    this._pos = 0;
    this._win = _hannWin(N);
    this._br  = _bitRev(N);
    this._re  = new Float32Array(N);
    this._im  = new Float32Array(N);
    this._fb  = _buildMelFB(80, N, sr, 80, 7600);
    this._dct = _buildDCT(40, 80);
    this._prevMfcc     = null;
    this._prevDelta    = null;
    this._prevMagSq    = null;
    this._rawBufEnabled = false;
    this._startFrame    = 0;
    this._finEsperado    = 0;
    this._muestrasPerdidas = 0;
    this._saltos           = 0;
    this.port.onmessage = ({ data }) => {
      if (data?.rawBuf !== undefined) this._rawBufEnabled = data.rawBuf;
    };
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch?.length) return true;
    for (let i = 0; i < ch.length; i++) {
      if (this._pos === 0) {
        this._startFrame = currentFrame + i;
        if (this._finEsperado !== 0 && this._startFrame !== this._finEsperado) {
          this._muestrasPerdidas += this._startFrame - this._finEsperado;
          this._saltos++;
        }
      }
      this._buf[this._pos++] = ch[i];
      if (this._pos === this._N) {
        this._pos = 0;
        this._finEsperado = this._startFrame + this._N;
        this.port.postMessage(this._extract());
      }
    }
    return true;
  }

  _extract() {
    const { _N: N, _sr: sr, _buf: buf, _win: win, _re: re, _im: im, _br: br, _fb: fb, _dct: dct } = this;
    for (let i = 0; i < N; i++) { re[i] = buf[i] * win[i]; im[i] = 0; }
    _fft(re, im, br);
    const half = N >> 1;
    const magSq = new Float32Array(half);
    for (let i = 0; i < half; i++) magSq[i] = re[i] * re[i] + im[i] * im[i];

    const mel = new Float32Array(80);
    for (let m = 0; m < 80; m++) {
      const row = fb[m]; let s = 0;
      for (let j = 0; j < row.length; j += 2) s += row[j + 1] * magSq[row[j]];
      mel[m] = Math.log(s + 1e-8);
    }

    const mfcc = new Float32Array(40);
    for (let n = 0; n < 40; n++) { let s = 0; for (let k = 0; k < 80; k++) s += dct[n * 80 + k] * mel[k]; mfcc[n] = s; }

    const delta = new Float32Array(40);
    if (this._prevMfcc)  for (let i = 0; i < 40; i++) delta[i] = mfcc[i] - this._prevMfcc[i];
    const ddelta = new Float32Array(40);
    if (this._prevDelta) for (let i = 0; i < 40; i++) ddelta[i] = delta[i] - this._prevDelta[i];
    this._prevMfcc  = mfcc;
    this._prevDelta = delta;

    const pitch    = _yin(buf, sr);
    const spectral = _spectral(magSq, sr, N, this._prevMagSq);
    const formants = _formants(buf, sr);
    this._prevMagSq = magSq;

    let sq = 0, zc = 0;
    for (let i = 0; i < N; i++) sq += buf[i] * buf[i];
    for (let i = 1; i < N; i++) if ((buf[i - 1] >= 0) !== (buf[i] >= 0)) zc++;
    const energy = Math.sqrt(sq / N);

    return { mel, mfcc, delta, ddelta, ...pitch, ...spectral, ...formants, energy, zcr: zc / N, vad: energy > 0.008,
             samplesLost: this._muestrasPerdidas, audioGaps: this._saltos,
             ...(this._rawBufEnabled ? { rawBuf: new Float32Array(buf), startFrame: this._startFrame } : {}) };
  }
}

registerProcessor('kodec-audio-processor', KodecAudioProcessor);
`;

const _CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c;
  }
  return t;
})();

export function _crc32(buf, start, end) {
  let crc = 0xFFFFFFFF;
  const bytes = new Uint8Array(buf, start, end - start);
  for (let i = 0; i < bytes.length; i++) {
    crc = _CRC32_TABLE[(crc ^ bytes[i]) & 0xFF] ^ (crc >>> 8);
  }
  return (crc ^ 0xFFFFFFFF) >>> 0;
}

function extractEuler(matrix) {
  const m    = matrix.data;
  const r20  = m[2], r21 = m[6], r22 = m[10];
  const r10  = m[1], r00 = m[0];
  const r01  = m[4], r11 = m[5];
  const ry   = Math.asin(clamp(-r20, -1, 1));
  const cosY = Math.cos(ry);
  return {
    pitch: cosY > 1e-6 ? +Math.atan2(r21, r22).toFixed(4) : +Math.atan2(-r01, r11).toFixed(4),
    yaw:   +ry.toFixed(4),
    roll:  cosY > 1e-6 ? +Math.atan2(r10, r00).toFixed(4) : 0,
  };
}


const GAMMA_THRESHOLD = 0.85;

function _encodeGamma(γ) {
  if (!γ) return 0;
  return Math.round(clamp((γ - 0.1) / 3.9, 0, 1) * 255);
}

function _landmarksBbox(landmarks, w, h) {
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const lm of landmarks) {
    if (lm.x < minX) minX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y > maxY) maxY = lm.y;
  }
  const x = Math.max(0, Math.floor(minX * w));
  const y = Math.max(0, Math.floor(minY * h));
  return { x, y, w: Math.min(w - x, Math.ceil((maxX - minX) * w)),
                   h: Math.min(h - y, Math.ceil((maxY - minY) * h)) };
}

let _gammaLumas = new Float64Array(0);
let _gammaOut   = new Uint8ClampedArray(0);
let _gammaImage = null;
const _gammaLut = new Uint8ClampedArray(256);

export function _medianInPlace(a, n) {
  const k = n >> 1;
  let lo = 0, hi = n - 1;
  while (hi > lo) {
    const p = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < p) i++;
      while (a[j] > p) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j)      hi = j;
    else if (k >= i) lo = i;
    else break;
  }
  return a[k];
}

function _faceLumaMedian(imageData, bbox) {
  const { data, width, height } = imageData;
  const x0 = Math.max(0, Math.round(bbox.x));
  const y0 = Math.max(0, Math.round(bbox.y));
  const x1 = Math.min(width,  Math.round(bbox.x + bbox.w));
  const y1 = Math.min(height, Math.round(bbox.y + bbox.h));

  const n = Math.max(0, (x1 - x0)) * Math.max(0, (y1 - y0));
  if (_gammaLumas.length < n) _gammaLumas = new Float64Array(n);
  let k = 0;
  for (let y = y0; y < y1; y++) {
    let i = (y * width + x0) * 4;
    for (let x = x0; x < x1; x++, i += 4) {
      _gammaLumas[k++] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    }
  }
  return k ? _medianInPlace(_gammaLumas, k) : null;
}

function _gammaFromMedian(median) {
  const safe = Math.max(10, Math.min(245, median));
  return Math.max(0.1, Math.min(4.0, Math.log(0.5) / Math.log(safe / 255)));
}

export function faceLuma(imageData, bbox) {
  const median = _faceLumaMedian(imageData, bbox);
  return median === null ? null : { median, gamma: _gammaFromMedian(median) };
}

export function gammaForFace(imageData, bbox) {
  return _gammaFromMedian(_faceLumaMedian(imageData, bbox) ?? 128);
}

export function applyGammaLut(imageData, gamma) {
  const { data, width, height } = imageData;
  for (let v = 0; v < 256; v++) _gammaLut[v] = Math.round(Math.pow(v / 255, gamma) * 255);
  if (_gammaOut.length !== data.length) {
    _gammaOut   = new Uint8ClampedArray(data.length);
    _gammaImage = new ImageData(_gammaOut, width, height);
  }
  for (let i = 0; i < data.length; i += 4) {
    _gammaOut[i]     = _gammaLut[data[i]];
    _gammaOut[i + 1] = _gammaLut[data[i + 1]];
    _gammaOut[i + 2] = _gammaLut[data[i + 2]];
    _gammaOut[i + 3] = data[i + 3];
  }
  return _gammaImage;
}

const _MAGIC     = new Uint8Array([0x4B, 0x50, 0x4E, 0x00]);

export class SileroGate {
  constructor({ url = SileroGate.DEFAULT_URL, threshold = 0.5, minRatio = 0.30 } = {}) {
    this.url = url;
    this.threshold = threshold;
    this.minRatio = minRatio;
    this._ses = null;
    this._Tensor = null;
    this.cargaMs = null;
    this._soltada = false;
    this._enCurso = null;
  }

  async init(sesionViva, Tensor) {
    if (this._ses) return this;
    this._soltada = false;
    const esSesion = typeof sesionViva?.run === 'function'
                  && typeof sesionViva?.constructor?.create === 'function';
    if (!esSesion) {
      throw new Error('SileroGate: could not reuse the onnxruntime session from '
                    + 'transformers.js — the object received is not an InferenceSession. Its '
                    + 'internals changed; check `model.sessions`.');
    }
    const Sesion = sesionViva.constructor;
    const t0 = (globalThis.performance ?? Date).now();
    const buf = await fetch(this.url).then((r) => {
      if (!r.ok) throw new Error(`SileroGate: could not download the model (${r.status}) from ${this.url}`);
      return r.arrayBuffer();
    });
    const ses = await Sesion.create(new Uint8Array(buf), { executionProviders: ['wasm'] });
    if (this._soltada) {
      try { await ses?.release?.(); } catch {   }
      throw new Error('SileroGate: released during init()');
    }
    this._ses = ses;
    this._Tensor = Tensor;
    this.cargaMs = Math.round((globalThis.performance ?? Date).now() - t0);
    return this;
  }

  async probabilities(pcm16k) {
    const ses = this._ses;
    if (!ses) throw new Error('SileroGate: call init() first');
    const pasada = this._pasada(ses, pcm16k);
    this._enCurso = pasada;
    try { return await pasada; } finally { if (this._enCurso === pasada) this._enCurso = null; }
  }

  async _pasada(ses, pcm16k) {
    const T = this._Tensor;
    let estado = new T('float32', new Float32Array(2 * 128), [2, 1, 128]);
    const sr = new T('int64', new BigInt64Array([16000n]), [1]);
    const out = [];
    for (let i = 0; i + 512 <= pcm16k.length; i += 512) {
      const y = await ses.run({
        input: new T('float32', pcm16k.slice(i, i + 512), [1, 512]),
        state: estado,
        sr,
      });
      if (!y?.output?.data || y.output.data.length === 0) {
        throw new Error('SileroGate: the model returned no `output`; is this the right .onnx?');
      }
      if (!y?.stateN) {
        throw new Error('SileroGate: the model returned no `stateN`; is this the v5 version?');
      }
      out.push(Number(y.output.data[0]));
      estado = y.stateN;
    }
    return out;
  }

  async release() {
    this._soltada = true;
    const ses = this._ses;
    this._ses = null;
    if (this._enCurso) await this._enCurso.catch(() => {});
    await ses?.release?.();
  }

  async judge(pcm16k) {
    const probs = await this.probabilities(pcm16k);
    if (!probs.length) return { windows: 0, ratio: null, mean: null, max: null, accepted: true };
    const voiced = probs.filter((p) => p >= this.threshold).length;
    const ratio = voiced / probs.length;
    return {
      windows: probs.length,
      voiced,
      ratio: +ratio.toFixed(3),
      mean: +(probs.reduce((s, p) => s + p, 0) / probs.length).toFixed(3),
      max: +Math.max(...probs).toFixed(3),
      accepted: ratio >= this.minRatio,
    };
  }
}

SileroGate.DEFAULT_URL =
  'https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.30/dist/silero_vad_v5.onnx';

export function makeMeter(specialLimit = 50257) {
  const acc = { suma: 0, n: 0 };
  const processor = (_inputIds, logits) => {
    const d = logits?.data;
    if (!d || !d.length) return logits;
    let max = -Infinity, arg = -1;
    for (let i = 0; i < d.length; i++) if (d[i] > max) { max = d[i]; arg = i; }
    if (arg >= 0 && Number.isFinite(max) && arg < specialLimit) {
      let sum = 0;
      for (let i = 0; i < d.length; i++) sum += Math.exp(d[i] - max);
      acc.suma += -Math.log(sum);
      acc.n++;
    }
    return logits;
  };
  return {
    processor,
    get result() { return acc.n ? acc.suma / acc.n : null; },
    get tokens() { return acc.n; },
  };
}

export function makeCutter(eosId, debeCortar) {
  let cortado = false;
  const processor = (_inputIds, logits) => {
    const d = logits?.data;
    if (!d || !d.length || !debeCortar()) return logits;
    d.fill(-Infinity);
    d[eosId] = 0;
    cortado = true;
    return logits;
  };
  return { processor, get cut() { return cortado; } };
}


const TF420 = Object.freeze({ remoteHost: 'https://huggingface.co/',
                              remotePathTemplate: '{model}/resolve/{revision}/', cacheKey: 'transformers-cache' });

export const LADDER_FILES = Object.freeze({
  'onnx-community/whisper-base|q4': Object.freeze(['config.json', 'onnx/encoder_model_q4.onnx',
    'onnx/decoder_model_merged_q4.onnx', 'generation_config.json', 'tokenizer.json',
    'tokenizer_config.json', 'preprocessor_config.json']),
});

export const WHISPER_REVISION =   (revisionFor('onnx-community/whisper-base', null));

export const MODEL_INTEGRITY = Object.freeze({
  [FACE_MODEL]: 'sha384-tYQh+yJE8llY+zO4RviZmWaSKs5W9tsB0ix5rjQVpF5/CLTqmwtP7bYtkUi2w65P',
  [HAND_MODEL]: 'sha384-uWvruVKd887ov8k43S+DBHCsi7UXXS+CKvvdM1PX00rjPzx/B0QrAPfJ1U9yKcze',
  [POSE_MODEL]: 'sha384-rCbh7FQOlfPSNaUIFE+77OZnvdP73KwV1c87AAxFvDCc/IwQVjeYcH/5AwdbX7Vw',
  ...Object.fromEntries(Object.entries({
    'config.json': 'sha384-2/rM/CAZfaWasRB7TC0UCA3OQirVhBDvhQHjMckNF40dpSrV0WmBk0u4dFjWLs9u',
    'onnx/encoder_model_q4.onnx': 'sha384-ruaJBxR/WIiT6mqgMXdhAtg+LdVffs0b/ACohy2hyEEjzrfOkeM8Bhov+tTf8ocu',
    'onnx/decoder_model_merged_q4.onnx': 'sha384-RRI5B6khewDepL11hLxzirgoQV4D1hzB/dVQE1YMbdQ/2rRN2qVPfe7lPAdryZUN',
    'generation_config.json': 'sha384-CIn72bLgdVVpyH0SpCNcQpVTs/GCIYvBNld20wuz2EWE0kpm+DQNJdWyXY18KXJ8',
    'tokenizer.json': 'sha384-tdKCAqsWji3s5ztuhFXX+wo7L/w9Y0j3uMacO05wXXTQaxena1LHn0Ro5NMxmTOv',
    'tokenizer_config.json': 'sha384-X+D02zTjAYCSEgW/HFZwJHo1b4XwKiPufBu18XLDdOwRnXvhgp43tTBwCreTmllM',
    'preprocessor_config.json': 'sha384-NcKvp3I824YpM5BtNsaZWsgNoxKmNH5nCXqEeJZFZaDbLshye1RSZNhxjXdOSYVW',
  }).map(([f, h]) => ['https://huggingface.co/onnx-community/whisper-base/resolve/' + WHISPER_REVISION + '/' + f, h])),
});

export function integrityFor(url) {
  return Object.prototype.hasOwnProperty.call(MODEL_INTEGRITY, url) ? MODEL_INTEGRITY[url] : undefined;
}

export function revisionFor(model, modelHost) {
  return model === 'onnx-community/whisper-base' && !modelHost ? '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c' : undefined;
}

export async function purgeStaleWhisper({ cachesImpl } = {}) {
  const cs = cachesImpl === undefined ? globalThis.caches : cachesImpl;
  if (!cs || typeof cs.open !== 'function') return { deleted: 0 };
  const viejo = 'https://huggingface.co/onnx-community/whisper-base/resolve/main/';
  let deleted = 0;
  try {
    const cache = await cs.open('transformers-cache');
    for (const req of await cache.keys()) {
      const u = typeof req === 'string' ? req : req.url;
      if (u.startsWith(viejo) && await cache.delete(u)) deleted++;
    }
  } catch {   }
  return { deleted };
}

export function cacheKeysFor({ remoteHost, remotePathTemplate, model, revision, files }) {
  const junta = (partes) => partes.map((p, i) => {
    let s = String(p);
    if (i > 0) s = s.replace(/^\/+/, '');
    if (i < partes.length - 1) { let fin = s.length; while (fin > 0 && s[fin - 1] === '/') fin--; s = s.slice(0, fin); }
    return s;
  }).join('/');
  const ruta = String(remotePathTemplate).replaceAll('{model}', model)
    .replaceAll('{revision}', encodeURIComponent(revision ?? 'main'));
  return files.map((f) => junta([remoteHost, ruta, f]));
}

export async function prefetchToCache({ files, cacheName, signal, fetchImpl, cachesImpl, storage,
                                        expectedBytes, onBytes, onStageDone }) {
  const pide = fetchImpl ?? globalThis.fetch;
  const cs = cachesImpl === undefined ? globalThis.caches : cachesImpl;
  const st = storage === undefined ? globalThis.navigator?.storage : storage;
  const falla = (reason, causa) => {
    const e =   (new Error('prefetch ' + reason + (causa ? ': ' + (causa.message ?? causa) : '')));
    e.reason = reason;
    return e;
  };
  if (signal?.aborted) throw falla('aborted');
  if (!cs || typeof cs.open !== 'function') return { prefetched: false, reason: 'unsupported' };
  let cache;
  try { cache = await cs.open(cacheName); } catch { return { prefetched: false, reason: 'unsupported' }; }
  const faltan = [];
  const sources = {};
  for (const f of files) {
    let hay = null;
    try { hay = await cache.match(f.url); } catch { hay = null; }
    if (hay) { sources[f.stage] ??= 'cache'; } else { faltan.push(f); sources[f.stage] = 'network'; }
  }
  const avisaHecha = (stage) => { try { onStageDone?.(stage, sources[stage]); } catch {   } };
  const pendientes = {};
  for (const f of faltan) pendientes[f.stage] = (pendientes[f.stage] ?? 0) + 1;
  for (const stage of Object.keys(sources)) if (!pendientes[stage]) avisaHecha(stage);
  if (!faltan.length) return { prefetched: true, source: 'cache', sources, bytes: 0 };
  if (expectedBytes > 0 && st && typeof st.estimate === 'function') {
    try {
      const { quota, usage } = await st.estimate();
      if (typeof quota === 'number' && quota - (usage ?? 0) < expectedBytes) {
        return { prefetched: false, reason: 'no-quota' };
      }
    } catch {   }
  }
  const ac = new AbortController();
  const corta = () => ac.abort();
  if (signal?.aborted) throw falla('aborted');
  signal?.addEventListener('abort', corta, { once: true });
  const llevados = {};
  let total = 0;
  const suma = (stage, n, totales) => {
    llevados[stage] = (llevados[stage] ?? 0) + n;
    total += n;
    try { onBytes?.(stage, llevados[stage], totales[stage]); } catch {   }
  };
  const motivo = (e) => (signal?.aborted ? 'aborted' : (e?.reason ?? 'error'));
  try {
    const resps = await Promise.all(faltan.map(async (f) => {
      let r;
      try { r = await pide(f.url, { signal: ac.signal }); } catch (e) {
        throw falla(signal?.aborted ? 'aborted' : 'network', e);
      }
      if (!r.ok) throw falla('network', new Error('HTTP ' + r.status));
      return r;
    })).catch((e) => { corta(); throw e; });
    const largo = (r) => {
      const n = Number(r.headers.get('content-length'));
      return (r.headers.get('content-encoding') || !(n >= 0) || r.headers.get('content-length') === null) ? null : n;
    };
    const totales = {};
    faltan.forEach((f, i) => {
      const n = largo(resps[i]);
      totales[f.stage] = (totales[f.stage] === null || n === null) ? null : (totales[f.stage] ?? 0) + n;
    });
    let primerFallo = null;
    await Promise.allSettled(faltan.map(async (f, i) => {
      const r = resps[i];
      const esperado = largo(r);
      const tipo = r.headers.get('content-type');
      try {
        if (esperado === null || /\.json$/i.test(f.url)) {
          const buf = new Uint8Array(await r.arrayBuffer());
          if (esperado !== null && buf.byteLength !== esperado) throw falla('error', new Error('length mismatch'));
          const h = { 'content-length': String(buf.byteLength) };
          if (tipo) h['content-type'] = tipo;
          await cache.put(f.url, new Response(buf, { headers: h }));
          suma(f.stage, buf.byteLength, totales);
        } else {
          let n = 0;
          const cuenta = new TransformStream({
            transform(trozo, c) { n += trozo.byteLength; suma(f.stage, trozo.byteLength, totales); c.enqueue(trozo); },
          });
          const h = { 'content-length': String(esperado) };
          if (tipo) h['content-type'] = tipo;
          await cache.put(f.url, new Response(r.body.pipeThrough(cuenta), { headers: h }));
          if (n !== esperado) throw falla('error', new Error('length mismatch: ' + n + ' of ' + esperado));
        }
        if (f.integrity) {
          const sutil = globalThis.crypto?.subtle;
          if (!sutil) throw falla('integrity', new Error('SubtleCrypto unavailable'));
          const guardada = await cache.match(f.url);
          const dig = new Uint8Array(await sutil.digest('SHA-384', await guardada.arrayBuffer()));
          let bin = '';
          for (const x of dig) bin += String.fromCharCode(x);
          if ('sha384-' + btoa(bin) !== f.integrity) throw falla('integrity', new Error('integrity mismatch for ' + f.url));
        }
        if (--pendientes[f.stage] === 0) avisaHecha(f.stage);
      } catch (e) {
        primerFallo ??= e?.reason ? e : falla(motivo(e), e);
        corta();
        try { await cache.delete(f.url); } catch {   }
      }
    }));
    if (primerFallo) throw primerFallo;
  } catch (e) {
    throw e?.reason && !signal?.aborted ? e : falla(motivo(e), e);
  } finally {
    signal?.removeEventListener('abort', corta);
  }
  return { prefetched: true, source: 'network', sources, bytes: total };
}

export const STT_WORKER_SRC = `
let asr = null, silero = null, Tensor = null;
let modCargado = null;

async function carga(url) { return await import(/* @vite-ignore */ url); }

const makeMeter = ${makeMeter.toString()};

const makeCutter = ${makeCutter.toString()};

const cortes = new Set();

const planoDesde = ${plainArtifactFrom.toString()};

const cacheKeysFor = ${cacheKeysFor.toString()};
const prefetchToCache = ${prefetchToCache.toString()};
const MODEL_INTEGRITY = ${JSON.stringify(MODEL_INTEGRITY)};
const revisionFor = ${revisionFor.toString()};
const purgeStaleWhisper = ${purgeStaleWhisper.toString()};

const SileroGate = ${SileroGate.toString()};

(typeof self !== 'undefined' ? self : globalThis).onmessage = async (e) => {
  const m = e.data ?? {};
  if (m.cmd === 'cut') { for (const id of m.ids ?? []) cortes.add(id); return; }
  try {
    if (m.cmd === 'prefetch') {
      const etapa = (stage, status, extra) => {
        try { self.postMessage({ id: m.id, etapa: Object.assign({ stage, status }, extra) }); } catch (e) {   }
      };
      etapa('stt-library', 'running');
      modCargado = await carga(m.transformersUrl);
      etapa('stt-library', 'done');
      const env = modCargado.env ?? {};
      const responde = (r) => self.postMessage(Object.assign({ id: m.id, ok: true }, r));
      if (env.version !== '4.2.0') { responde({ prefetched: false, reason: 'library-mismatch' }); return; }
      if (!(env.useBrowserCache && !env.useCustomCache && env.useWasmCache) || !env.cacheKey) {
        responde({ prefetched: false, reason: 'cache-disabled' });
        return;
      }
      const revision = revisionFor(m.model, m.modelHost);
      if (revision) await purgeStaleWhisper({});
      const claves = cacheKeysFor({ remoteHost: m.modelHost || env.remoteHost,
                                    remotePathTemplate: env.remotePathTemplate, model: m.model, revision, files: m.files });
      const tabla = m.integrity ?? MODEL_INTEGRITY;
      const ficheros = claves.map((url) => ({ url, stage: 'stt-weights', integrity: tabla[url] }))
        .concat(m.wasmPaths ? [m.wasmPaths.wasm, m.wasmPaths.mjs].map((url) => ({ url, stage: 'stt-runtime' })) : []);
      const etapasPre = m.wasmPaths ? ['stt-weights', 'stt-runtime'] : ['stt-weights'];
      for (const st of etapasPre) etapa(st, 'running', { vigila: true });
      const hechas = new Set();
      const hecha = (stage, source) => { if (!hechas.has(stage)) { hechas.add(stage); etapa(stage, 'done', { source }); } };
      let r;
      try {
        r = await prefetchToCache({ files: ficheros, cacheName: env.cacheKey, expectedBytes: m.expectedBytes,
          onBytes: (stage, bytes, total) => etapa(stage, 'bytes', { bytes, total }), onStageDone: hecha });
      } catch (err) {
        const reason = err && (err.reason === 'network' || err.reason === 'integrity') ? err.reason : 'error';
        for (const st of etapasPre) if (!hechas.has(st)) etapa(st, 'failed', { reason });
        responde({ prefetched: false, reason, error: String(err && err.message || err) });
        return;
      }
      if (r.prefetched) {
        for (const st of etapasPre) hecha(st, r.sources[st]);
      }
      responde(r);
      return;
    }

    if (m.cmd === 'load') {
      const t0 = Date.now();
      let msImportar = null, msSesion = null, msSilero = null;
      const etapa = (stage, status, extra) => {
        try { self.postMessage({ id: m.id, etapa: Object.assign({ stage, status }, extra) }); } catch (e) {   }
      };
      const mod = modCargado ?? await (async () => {
        etapa('stt-library', 'running');
        const x = await carga(m.transformersUrl);
        etapa('stt-library', 'done');
        return x;
      })();
      msImportar = Date.now() - t0;
      const { pipeline, env } = mod;
      Tensor = mod.Tensor;
      const wasmPathsDeLaLibreria = env.backends?.onnx?.wasm?.wasmPaths;
      env.allowLocalModels = false;
      if (m.modelHost) env.remoteHost = m.modelHost;
      let device = m.device;
      let cayoDe = null;
      let artifact = 'webgpu';
      const cargaSesion = async (dev, wasmPaths) => {
        const base = wasmPaths ?? wasmPathsDeLaLibreria;
        let plano = null;
        if (dev === 'wasm') {
          if (wasmPaths) {
            artifact = 'explicit';
          } else {
            plano = planoDesde(base);
            artifact = plano ? 'plain' : 'from-library';
          }
        } else if (dev === 'webgpu') {
          artifact = 'webgpu';
        } else {
          artifact = null;
        }
        if (env.backends?.onnx?.wasm) {
          env.backends.onnx.wasm.wasmPaths = dev === 'wasm' ? (plano ?? base) : base;
        }
        return await pipeline('automatic-speech-recognition', m.model, {
          device: dev, dtype: m.dtype, revision: revisionFor(m.model, m.modelHost),
          progress_callback: m.conProgreso
            ? (pr) => { try { self.postMessage({ id: m.id, progreso: pr }); } catch (e) {   } }
            : undefined,
        });
      };
      if (!m.predescargado) {
        etapa('stt-weights', 'running', m.conProgreso ? { vigila: true } : undefined);
        etapa('stt-runtime', 'running');
      }
      etapa('stt-session', 'running');
      if (device === 'webgpu' && !m.wasmPaths && !m.wasmPathsExplicito) {
        cayoDe = device;
        device = 'wasm';
        asr = await cargaSesion(device, null);
      } else {
        try {
          asr = await cargaSesion(device, m.wasmPaths);
        } catch (err) {
          if (device !== 'webgpu') throw err;
          cayoDe = device;
          device = 'wasm';
          asr = await cargaSesion(device, m.wasmPathsExplicito ?? null);
        }
      }
      if (!m.predescargado) {
        etapa('stt-weights', 'done');
        etapa('stt-runtime', 'done');
      }
      etapa('stt-session', 'done');
      msSesion = Date.now() - t0 - msImportar;
      const tSilero = Date.now();
      if (m.sileroUrl) {
        etapa('vad', 'running');
        try {
          silero = await new SileroGate({ url: m.sileroUrl, threshold: m.sileroThreshold,
                                          minRatio: m.sileroMinRatio })
                          .init(asr.model.sessions.model, Tensor);
          etapa('vad', 'done');
        } catch (err) {
          silero = null;
          etapa('vad', 'failed', { reason: 'error' });
        }
      }
      msSilero = Date.now() - tSilero;
      const gc = asr?.model?.generation_config ?? {};
      const l2i = gc.lang_to_id ?? null;
      self.postMessage({
        id: m.id, ok: true,
        esMultilingue: !!l2i && Object.keys(l2i).length > 1,
        validLanguages: l2i ? Object.keys(l2i).map((k) => k.replace(/[<|>]/g, '').trim()) : [],
        sileroReady: !!silero,
        device,
        cayoDe,
        artifact,
        cargaMs: Date.now() - t0,
        msImportar, msSesion, msSilero,
      });
      return;
    }

    if (m.cmd === 'infer') {
      if (!asr) throw new Error('the speech model is not loaded in the worker');
      let veredicto = null;
      let sileroError = null;
      if (m.conSilero && silero) {
        try { veredicto = await silero.judge(m.audio); }
        catch (err) { sileroError = String(err?.message ?? err); }
      }
      if (m.sileroDiscards && veredicto && veredicto.accepted === false) {
        cortes.delete(m.id);
        self.postMessage({ id: m.id, ok: true, texto: '', avgLogprob: null, tokens: 0,
                           sileroRatio: veredicto.ratio, silero: veredicto, sileroError,
                           descartadoPorSilero: true });
        return;
      }
      const eos = asr?.model?.generation_config?.eos_token_id ?? 50257;
      const medidor = makeMeter(eos);
      const cortador = makeCutter(eos, () => cortes.has(m.id));
      const saltada = cortes.has(m.id);
      let out;
      try {
        out = saltada ? { text: '' }
            : await asr(m.audio, { language: m.language, task: m.task,
                                   logits_processor: [medidor.processor, cortador.processor] });
      } finally { cortes.delete(m.id); }
      self.postMessage({ id: m.id, ok: true, texto: out?.text ?? '',
                         avgLogprob: medidor.result, tokens: medidor.tokens,
                         sileroRatio: veredicto ? veredicto.ratio : null,
                         silero: veredicto, sileroError, cut: saltada || cortador.cut });
      return;
    }

    throw new Error('unknown command: ' + m.cmd);
  } catch (err) {
    self.postMessage({ id: m.id, ok: false, error: String(err?.message ?? err) });
  }
};
`;

const _ZERO_MEL   = new Float32Array(N_MEL);
const _ZERO_MFCC  = new Float32Array(N_MFCC);
function _audioDataVacio() {
  return {
    mel: _ZERO_MEL, mfcc: _ZERO_MFCC, delta: _ZERO_MFCC, ddelta: _ZERO_MFCC,
    f0: 0, voiced: 0, hnr: -40, aperiodicity: 0, shimmer: 0,
    centroid: 0, spread: 0, rolloff: 0, flux: 0, flatness: 0,
    f1: 0, f2: 0, f3: 0, bw1: 0, bw2: 0,
    energy: 0, zcr: 0, vad: false
  };
}


const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0';
const ORT_VERSION = '1.26.0-dev.20260416-b7804b056c';

async function loadTransformers({ transformers = null, transformersUrl = null } = {}) {
  if (transformers) return transformers;
  return import(/* @vite-ignore */ /* webpackIgnore: true */ transformersUrl ?? TRANSFORMERS_URL);
}


const VOICED_FRAME_THRESHOLD = 0.5;

export class VadChunker {
  constructor({
    sampleRate     = 16000,
    frameMs        = 30,
    energyThreshold = null,
    silenceMs      = 600,
    minSpeechMs    = 150,
    maxUtteranceMs = 15000,
    noiseRatio     = 3.0,
    minThreshold   = 0.002,
    minVoicedRatio = 0.30,
    exitRatio      = 0.6,
    onDiscard      = null,
  } = {}) {
    this.sampleRate    = sampleRate;
    this._frameLen     = Math.max(1, Math.round(sampleRate * frameMs / 1000));
    this._fixedThreshold = energyThreshold;
    this._noiseRatio   = noiseRatio;
    this._minThreshold = minThreshold;
    this._minVoicedRatio = minVoicedRatio;
    this.exitRatio     = exitRatio;
    this._onDiscard    = onDiscard;
    if (this._minVoicedRatio > 0 && Math.floor(this._frameLen / Math.max(1, Math.round(sampleRate / 2000))) < 40) {
      console.warn(`[kodec] frameMs=${frameMs} is too short to measure voicedness (~20 ms are `
        + 'needed): minVoicedRatio is disabled. Without it, noise can reach Whisper and come back '
        + 'as an invented sentence.');
      this._minVoicedRatio = 0;
    }
    this._noiseFloor   = 0;
    this._stuckRuns    = 0;
    this._silenceFrames = Math.max(1, Math.round(silenceMs    / frameMs));
    this._minFrames     = Math.max(1, Math.round(minSpeechMs  / frameMs));
    this._maxFrames     = Math.max(1, Math.round(maxUtteranceMs / frameMs));
    this.stats = { utterances: 0, discardedShort: 0, discardedNoise: 0, discardedUnvoiced: 0,
                   framesSeen: 0, voicedFrames: 0 };
    this._reset();
    this._pending = new Float32Array(0);
    this._samplesSeen = 0;
  }

  _reset() {
    this._inSpeech     = false;
    this._silenceRun   = 0;
    this._frames       = [];
    this._runRms       = [];
    this._runVoiced    = 0;
    this._speechFrames = 0;
    this._uttStart     = null;
  }

  static _rms(frame) {
    let s = 0;
    for (let i = 0; i < frame.length; i++) s += frame[i] * frame[i];
    return Math.sqrt(s / frame.length);
  }

  static _voicedness(frame, sampleRate) {
    const paso = Math.max(1, Math.round(sampleRate / 2000));
    const n = Math.floor(frame.length / paso);
    if (n < 40) return 0;
    const x = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let j = 0; j < paso; j++) acc += frame[i * paso + j];
      x[i] = acc / paso;
    }
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let energia = 0;
    for (let i = 0; i < n; i++) { x[i] -= mean; energia += x[i] * x[i]; }
    if (energia <= 0) return 0;

    const fs = sampleRate / paso;
    const lagMin = Math.max(2, Math.floor(fs / 400));
    const lagMax = Math.min(n - 20, Math.floor(fs / 70));
    if (lagMax <= lagMin) return 0;

    let mejor = 0;
    for (let lag = lagMin; lag <= lagMax; lag++) {
      let num = 0, e1 = 0, e2 = 0;
      for (let i = 0; i + lag < n; i++) {
        num += x[i] * x[i + lag];
        e1  += x[i] * x[i];
        e2  += x[i + lag] * x[i + lag];
      }
      const den = Math.sqrt(e1 * e2);
      if (den > 0) {
        const r = num / den;
        if (r > mejor) mejor = r;
      }
    }
    return mejor;
  }

  get threshold() {
    if (this._fixedThreshold !== null) return this._fixedThreshold;
    return Math.max(this._noiseFloor * this._noiseRatio, this._minThreshold);
  }

  _trackNoise(rms) {
    const a = rms < this._noiseFloor ? 0.3 : 0.02;
    this._noiseFloor = this._noiseFloor * (1 - a) + rms * a;
  }

  _learnFromStuck() {
    if (this._fixedThreshold !== null) return;
    if (++this._stuckRuns < 3) return;
    if (!this._runRms.length) return;
    const sorted = [...this._runRms].sort((a, b) => a - b);
    const p10 = sorted[Math.floor(sorted.length * 0.1)];
    this._noiseFloor = Math.max(this._noiseFloor, p10);
  }

  _emitIfValid(out, endSample, closedBy) {
    if (this._speechFrames > 0 && this._speechFrames < this._minFrames) this.stats.discardedShort++;
    if (this._speechFrames >= this._minFrames && this._minVoicedRatio > 0) {
      const ratio = this._runVoiced / this._speechFrames;
      if (ratio < this._minVoicedRatio) {
        this.stats.discardedUnvoiced++;
        this._reset();
        return;
      }
    }
    if (this._speechFrames >= this._minFrames) {
      this.stats.utterances++;
      const n = this._frames.reduce((a, f) => a + f.length, 0);
      const u = new Float32Array(n);
      let off = 0;
      for (const f of this._frames) { u.set(f, off); off += f.length; }
      out.push({ samples: u, startSample: this._uttStart ?? 0, endSample, closedBy,
                 closingWaitMs: closedBy === 'silence'
                   ? Math.round(this._silenceFrames * (this._frameLen / this.sampleRate) * 1000)
                   : 0 });
    }
    this._reset();
  }

  push(samples) {
    const out = [];
    let buf;
    if (this._pending.length) {
      buf = new Float32Array(this._pending.length + samples.length);
      buf.set(this._pending, 0);
      buf.set(samples, this._pending.length);
    } else {
      buf = samples instanceof Float32Array ? samples : Float32Array.from(samples);
    }

    const base = this._samplesSeen - (buf.length - samples.length);

    let i = 0;
    for (; i + this._frameLen <= buf.length; i += this._frameLen) {
      const frame = buf.subarray(i, i + this._frameLen);
      const rms = VadChunker._rms(frame);
      const thr = this.threshold;
      const voiced = this._inSpeech ? rms >= thr * this.exitRatio : rms >= thr;
      if (!this._inSpeech) this._trackNoise(rms);
      this.stats.framesSeen++;
      if (voiced) this.stats.voicedFrames++;

      const frameStart = base + i;
      if (voiced) {
        if (!this._inSpeech) this._uttStart = frameStart;
        this._inSpeech = true;
        this._silenceRun = 0;
        this._frames.push(Float32Array.from(frame));
        this._runRms.push(rms);
        this._speechFrames++;
        if (this._minVoicedRatio > 0
            && VadChunker._voicedness(frame, this.sampleRate) >= VOICED_FRAME_THRESHOLD) {
          this._runVoiced++;
        }
        if (this._frames.length >= this._maxFrames) {
          const esVoz = this._minVoicedRatio > 0 && this._speechFrames > 0
            && this._runVoiced / this._speechFrames >= this._minVoicedRatio;
          if (esVoz) this._stuckRuns = 0;
          const wasStuck = !esVoz && this._stuckRuns >= 2;
          if (!esVoz) this._learnFromStuck();
          if (wasStuck) {
            const perdidoMs = Math.round(this._frames.length * this._frameLen * 1000 / this.sampleRate);
            this.stats.discardedNoise++;
            this._reset();
            this._onDiscard?.({ reason: 'anti-stuck', discardedAudioMs: perdidoMs });
          } else {
            this._emitIfValid(out, frameStart + this._frameLen, 'max-length');
          }
        }
      } else if (this._inSpeech) {
        this._frames.push(Float32Array.from(frame));
        this._silenceRun++;
        if (this._silenceRun >= this._silenceFrames) {
          this._stuckRuns = 0;
          this._emitIfValid(out, frameStart + this._frameLen, 'silence');
        }
      }
    }
    this._pending = buf.slice(i);
    this._samplesSeen += samples.length;
    return out;
  }

  flush() {
    const out = [];
    const end = this._samplesSeen;
    if (this._pending.length && this._inSpeech) {
      this._frames.push(Float32Array.from(this._pending));
    }
    this._pending = new Float32Array(0);
    this._emitIfValid(out, end, 'flush');
    return out.length ? out[0] : null;
  }
}

export function resampleTo16k(samples, srcRate) {
  if (srcRate === 16000) return samples instanceof Float32Array ? samples : Float32Array.from(samples);
  const ratio = srcRate / 16000;
  const outLen = Math.max(0, Math.floor(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio, i0 = Math.floor(pos), frac = pos - i0;
    const a = samples[i0], b = i0 + 1 < samples.length ? samples[i0 + 1] : a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}



function _hann(N) {
  const w = new Float32Array(N);
  for (let i = 0; i < N; i++) w[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (N - 1)));
  return w;
}

function _bitRev(N) {
  const log2N = Math.log2(N) | 0;
  const rev = new Uint32Array(N);
  for (let i = 0; i < N; i++) {
    let x = i, r = 0;
    for (let b = 0; b < log2N; b++) { r = (r << 1) | (x & 1); x >>= 1; }
    rev[i] = r;
  }
  return rev;
}

function _fft(re, im, br) {
  const N = re.length;
  for (let i = 0; i < N; i++) {
    if (br[i] > i) {
      let t;
      t = re[i]; re[i] = re[br[i]]; re[br[i]] = t;
      t = im[i]; im[i] = im[br[i]]; im[br[i]] = t;
    }
  }
  for (let s = 1; s < N; s <<= 1) {
    const m = s << 1;
    const ang = -Math.PI / s;
    const wr0 = Math.cos(ang), wi0 = Math.sin(ang);
    for (let k = 0; k < N; k += m) {
      let wr = 1, wi = 0;
      for (let j = 0; j < s; j++) {
        const u = k + j, v = k + j + s;
        const tr = wr * re[v] - wi * im[v];
        const ti = wr * im[v] + wi * re[v];
        re[v] = re[u] - tr; im[v] = im[u] - ti;
        re[u] = re[u] + tr; im[u] = im[u] + ti;
        const nwr = wr * wr0 - wi * wi0;
        wi = wr * wi0 + wi * wr0; wr = nwr;
      }
    }
  }
}

function _buildMelFB(M, N, sr, fLow, fHigh) {
  const hz2mel = f => 2595 * Math.log10(1 + f / 700);
  const mel2hz = m => 700 * (Math.pow(10, m / 2595) - 1);
  const mLow = hz2mel(fLow), mHigh = hz2mel(fHigh);
  const hzPts = new Float32Array(M + 2);
  for (let i = 0; i <= M + 1; i++) hzPts[i] = mel2hz(mLow + i * (mHigh - mLow) / (M + 1));
  const bins = new Uint16Array(M + 2);
  for (let i = 0; i <= M + 1; i++) bins[i] = Math.round(hzPts[i] * (N + 1) / sr);
  const fb = [];
  for (let m = 0; m < M; m++) {
    const row = [];
    const lo = bins[m], ctr = bins[m + 1], hi = bins[m + 2];
    for (let k = lo; k <= hi && k <= (N >> 1); k++) {
      const w = k < ctr
        ? (ctr > lo ? (k - lo) / (ctr - lo) : 0)
        : (hi  > ctr ? (hi - k) / (hi - ctr) : 0);
      if (w > 0) { row.push(k); row.push(w); }
    }
    fb.push(row);
  }
  return fb;
}

function _buildDCT(nC, nB) {
  const m = new Float32Array(nC * nB);
  for (let n = 0; n < nC; n++) {
    const sc = n === 0 ? Math.sqrt(1 / nB) : Math.sqrt(2 / nB);
    for (let k = 0; k < nB; k++) m[n * nB + k] = sc * Math.cos(Math.PI * n * (k + 0.5) / nB);
  }
  return m;
}


export function embedUtterance(samples, sampleRate = 16000,
                               { nMel = 40, nMfcc = 20, win = 400, hop = 160, nfft = 512 } = {}) {
  if (!samples || samples.length < win) return null;
  const hann = _hann(win);
  const br   = _bitRev(nfft);
  const fb   = _buildMelFB(nMel, nfft, sampleRate, 20, sampleRate / 2);
  const dct  = _buildDCT(nMfcc, nMel);
  const re   = new Float32Array(nfft);
  const im   = new Float32Array(nfft);

  const dim   = nMfcc - 1;
  const sum   = new Float64Array(dim);
  const sumsq = new Float64Array(dim);
  let frames = 0;

  for (let start = 0; start + win <= samples.length; start += hop) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < win; i++) re[i] = samples[start + i] * hann[i];
    _fft(re, im, br);
    const mel = new Float32Array(nMel);
    for (let m = 0; m < nMel; m++) {
      const row = fb[m]; let s = 0;
      for (let j = 0; j < row.length; j += 2) { const k = row[j]; s += row[j + 1] * (re[k] * re[k] + im[k] * im[k]); }
      mel[m] = Math.log(s + 1e-8);
    }
    for (let n = 1; n < nMfcc; n++) {
      let s = 0;
      for (let k = 0; k < nMel; k++) s += dct[n * nMel + k] * mel[k];
      sum[n - 1]   += s;
      sumsq[n - 1] += s * s;
    }
    frames++;
  }
  if (frames === 0) return null;

  const emb = new Float32Array(dim * 2);
  for (let d = 0; d < dim; d++) {
    const mean = sum[d] / frames;
    const varr = Math.max(0, sumsq[d] / frames - mean * mean);
    emb[d]       = mean;
    emb[dim + d] = Math.sqrt(varr);
  }
  let norm = 0;
  for (let i = 0; i < emb.length; i++) norm += emb[i] * emb[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < emb.length; i++) emb[i] /= norm;
  return emb;
}

function _dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}


export class OnlineDiarizer {
  constructor({ threshold = 0.7, maxSpeakers = 6 } = {}) {
    this._t   = threshold;
    this._max = maxSpeakers;
    this.reset();
  }

  reset() {
    this._centroids = [];
    this._counts    = [];
  }

  _label(i) { return `S${i + 1}`; }

  assign(emb) {
    if (!emb) return null;
    if (this._centroids.length === 0) {
      this._centroids.push(Float32Array.from(emb));
      this._counts.push(1);
      return this._label(0);
    }
    let best = -1, bestSim = -Infinity;
    for (let i = 0; i < this._centroids.length; i++) {
      const s = _dot(this._centroids[i], emb);
      if (s > bestSim) { bestSim = s; best = i; }
    }
    if (bestSim >= this._t || this._centroids.length >= this._max) {
      this._update(best, emb);
      return this._label(best);
    }
    this._centroids.push(Float32Array.from(emb));
    this._counts.push(1);
    return this._label(this._centroids.length - 1);
  }

  assignUtterance(samples, sampleRate = 16000, opts = {}) {
    return this.assign(embedUtterance(samples, sampleRate, opts));
  }

  _update(i, emb) {
    const c = this._centroids[i], n = this._counts[i];
    for (let k = 0; k < c.length; k++) c[k] = (c[k] * n + emb[k]) / (n + 1);
    let norm = 0;
    for (let k = 0; k < c.length; k++) norm += c[k] * c[k];
    norm = Math.sqrt(norm) || 1;
    for (let k = 0; k < c.length; k++) c[k] /= norm;
    this._counts[i] = n + 1;
  }
}


const VERSION_REGISTRO = 4;
const CLAVE_REGISTRO = `kodec.stt.v${VERSION_REGISTRO}`;

const CLAVE_V2_OBSOLETA = 'kodec.stt.intentando.v2';

const CLAVE_V3_OBSOLETA = 'kodec.stt.v3';

const CLAVE_NONCE = 'kodec.stt.tab';

let _noncePestana = null;

function nonceDePestana() {
  if (_noncePestana !== null) return _noncePestana;
  const genera = () => {
    try {
      const u = globalThis.crypto?.randomUUID?.();
      if (u) return u;
    } catch {   }
    return `p${Math.floor(performance.now() * 1000)}`;
  };
  try {
    const ss = globalThis.sessionStorage;
    if (ss) {
      const guardado = ss.getItem(CLAVE_NONCE);
      if (typeof guardado === 'string' && guardado.length > 0) {
        _noncePestana = guardado;
        return _noncePestana;
      }
      const nuevo = genera();
      ss.setItem(CLAVE_NONCE, nuevo);
      _noncePestana = nuevo;
      return _noncePestana;
    }
  } catch {   }
  _noncePestana = genera();
  return _noncePestana;
}

export function tabNonce() { return nonceDePestana(); }

const ESCALERA = [
  { device: 'webgpu', model: 'onnx-community/whisper-base', dtype: 'q4', weightsMb: 145,
    runtimeMb: 22.5 },
];

function almacen() {
  try {
    const s = globalThis.localStorage;
    const k = '__kodec_probe__';
    s.setItem(k, '1');
    s.removeItem(k);
    return s;
  } catch { return null; }
}

export function registryKey() { return CLAVE_REGISTRO; }

export function learnedState() {
  const almacenado = almacen();
  const storageAvailable = almacenado !== null;
  let crudo = null;
  if (storageAvailable) {
    try { crudo = almacenado.getItem(CLAVE_REGISTRO); } catch { crudo = null; }
  }
  const recordExisted = typeof crudo === 'string' && crudo.length > 0;
  const r = consolidaRegistro() ?? REGISTRO_VACIO();
  let attemptInFlight = false;
  if (storageAvailable) {
    let tras = null;
    try { tras = almacenado.getItem(CLAVE_REGISTRO); } catch { tras = null; }
    if (typeof tras === 'string' && tras.length > 0) {
      try {
        const j = JSON.parse(tras);
        attemptInFlight = !!(j && typeof j === 'object' && j.intento
                             && typeof j.intento === 'object' && j.intento.salidaLimpia !== true);
      } catch { attemptInFlight = false; }
    }
  }
  return {
    recordExisted,
    pristine: storageAvailable
      ? (r.murioEn === null && r.veto === null && !attemptInFlight)
      : null,
    diedAtRung: r.murioEn,
    diedWithArtifact: r.murioConArtefacto,
    diedWithExecutor: r.murioConEjecutor,
    veto: vetoPublico(r.veto),
    worstStallMs: r.worstStallMs,
    worstLatencyMs: r.worstLatencyMs,
    worstDeviceCostMs: r.worstDeviceCostMs,
    retryUsed: r.reintentoUsado,
    attemptInFlight,
    storageAvailable,
  };
}

const REGISTRO_VACIO = () => ({ murioEn: null, murioConModelos: null, murioConArtefacto: null,
                                murioConEjecutor: null, reintentoUsado: false,
                                intento: null, worstStallMs: null, worstLatencyMs: null,
                                worstDeviceCostMs: null,
                                intentosDescartadosPorCortos: 0, murioTrasMs: null, veto: null });

function pesoOpcionales(m) {
  if (!m || typeof m !== 'object') return 0;
  return (m.hands === true ? 1 : 0) + (m.body === true ? 1 : 0);
}

const VIEJO = (r, nuevo, viejo) => (r?.[nuevo] !== undefined ? r[nuevo] : r?.[viejo]);
const VALOR_VIEJO = { latencia: 'latency', paron: 'stall', plano: 'plain',
                      'de-la-libreria': 'from-library', 'explícito': 'explicit',
                      explicit: 'explicit' };
const valor = (v) => (typeof v === 'string' ? (VALOR_VIEJO[v] ?? v) : v);

function leeRegistro() {
  const s = almacen();
  if (!s) return null;
  try { s.removeItem(CLAVE_V2_OBSOLETA); } catch {   }
  try { s.removeItem(CLAVE_V3_OBSOLETA); } catch {   }
  let r;
  try { r = JSON.parse(s.getItem(CLAVE_REGISTRO) ?? 'null'); } catch { return REGISTRO_VACIO(); }
  if (!r || typeof r !== 'object' || Array.isArray(r)) return REGISTRO_VACIO();
  const ent = (v) => (Number.isInteger(v) && v >= 0 ? v : null);
  const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  return {
    murioEn: ent(r.murioEn),
    murioConModelos: (r.murioConModelos && typeof r.murioConModelos === 'object')
                       ? r.murioConModelos : null,
    murioConArtefacto: typeof r.murioConArtefacto === 'string' ? valor(r.murioConArtefacto) : null,
    murioConEjecutor: typeof r.murioConEjecutor === 'string' ? r.murioConEjecutor : null,
    reintentoUsado: r.reintentoUsado === true,
    intentosDescartadosPorCortos: ent(r.intentosDescartadosPorCortos) ?? 0,
    murioTrasMs: num(r.murioTrasMs),
    intento: (r.intento && typeof r.intento === 'object'
              && ent(VIEJO(r.intento, 'rung', 'escalon')) !== null)
      ? { rung: ent(VIEJO(r.intento, 'rung', 'escalon')),
          modelos: (r.intento.modelos && typeof r.intento.modelos === 'object')
                     ? r.intento.modelos : null,
          nonce: typeof r.intento.nonce === 'string' ? r.intento.nonce : null,
          salidaLimpia: r.intento.salidaLimpia === true,
          artifact: typeof VIEJO(r.intento, 'artifact', 'artefacto') === 'string'
                      ? valor(VIEJO(r.intento, 'artifact', 'artefacto')) : null,
          executor: typeof VIEJO(r.intento, 'executor', 'ejecutor') === 'string'
                      ? VIEJO(r.intento, 'executor', 'ejecutor') : null,
          empezoEn: num(r.intento.empezoEn),
          id: typeof r.intento.id === 'string' ? r.intento.id : null,
          carga: typeof r.intento.carga === 'string' ? r.intento.carga : null,
          desde: (r.intento.desde === 'pre-pipeline' || r.intento.desde === 'pre-descarga')
                   ? r.intento.desde : null }
      : null,
    worstStallMs: num(VIEJO(r, 'worstStallMs', 'peorParonMs')),
    worstLatencyMs: num(VIEJO(r, 'worstLatencyMs', 'peorLatenciaMs')),
    worstDeviceCostMs: num(r.worstDeviceCostMs),
    veto: (r.veto && typeof r.veto === 'object'
           && typeof VIEJO(r.veto, 'executor', 'ejecutor') === 'string')
      ? { executor: VIEJO(r.veto, 'executor', 'ejecutor'),
          navegador: typeof r.veto.navegador === 'string' ? r.veto.navegador : null,
          reason: valor(VIEJO(r.veto, 'reason', 'motivo')) === 'latency' ? 'latency' : 'stall',
          latencyMs: num(VIEJO(r.veto, 'latencyMs', 'latenciaMs')),
          stallMs: num(VIEJO(r.veto, 'stallMs', 'paronMs')),
          baseFps: num(r.veto.baseFps),
          provisional: r.veto.provisional === true,
          model: valor(r.veto.model) ?? 'onnx-community/whisper-base',
          atEpochMs: num(r.veto.atEpochMs),
          magnitude: r.veto.magnitude === 'latencyMs' ? 'latencyMs'
                   : r.veto.magnitude === 'deviceCostMs' ? 'deviceCostMs' : null }
      : null,
  };
}

function escribeRegistro(r) {
  const s = almacen();
  try { s?.setItem(CLAVE_REGISTRO, JSON.stringify(r)); } catch {   }
}

const CLAVE_CARGA = Symbol.for('kodec.stt.carga');

let _cargaLocal = null;

function idDeCarga() {
  const ya = cargaActual();
  if (ya !== null) return ya;
  let u = null;
  try { u = globalThis.crypto?.randomUUID?.() ?? null; } catch { u = null; }
  const nuevo = u ?? `c${Date.now()}-${Math.random()}`;
  try {
      (globalThis)[CLAVE_CARGA] = nuevo;
    if (  (globalThis)[CLAVE_CARGA] === nuevo) return nuevo;
  } catch {   }
  _cargaLocal = nuevo;
  return nuevo;
}

function cargaActual() {
  let v;
  try { v =   (globalThis)[CLAVE_CARGA]; } catch { v = undefined; }
  if (typeof v === 'string') return v;
  return _cargaLocal;
}

function consolidaRegistro() {
  const r = leeRegistro();
  if (!r) return null;
  if (!r.intento) return r;
  if (r.intento.nonce && r.intento.nonce !== nonceDePestana()) return r;
  const carga = cargaActual();
  if (r.intento.carga && carga !== null && r.intento.carga === carga) return r;
  const bruto = r.intento.empezoEn === null ? null : Date.now() - r.intento.empezoEn;
  const vividoMs = (bruto !== null && bruto < 0) ? null : bruto;
  const demasiadoCorto = vividoMs !== null && vividoMs < MINIMO_PARA_CONTAR_MS
    && r.intento.desde !== 'pre-pipeline';
  if (!r.intento.salidaLimpia && demasiadoCorto) {
    r.intentosDescartadosPorCortos = (r.intentosDescartadosPorCortos ?? 0) + 1;
  } else if (!r.intento.salidaLimpia) {
    r.murioEn = Math.max(r.murioEn ?? -1, r.intento.rung);
    r.murioConModelos = r.intento.modelos ?? null;
    r.murioConArtefacto = r.intento.artifact ?? null;
    r.murioConEjecutor = r.intento.executor ?? null;
    r.murioTrasMs = vividoMs;
  }
  r.intento = null;
  escribeRegistro(r);
  return r;
}

export function safeConfiguration(ctx = {}) {
  const ultimo = ESCALERA.length - 1;
  const r = consolidaRegistro();
  const muertes = r?.murioEn ?? null;
  const base = { rungs: ESCALERA.length, retryBecauseLighter: false };
  if (muertes === null) {
    return { ...ESCALERA[0], ...base, rung: 0, degradedByDeath: false, exhausted: false };
  }
  if (!r.reintentoUsado
      && pesoOpcionales(ctx.models) < pesoOpcionales(r.murioConModelos)) {
    return { ...ESCALERA[muertes], ...base, rung: muertes, degradedByDeath: false,
             exhausted: false, retryBecauseLighter: true };
  }
  const rung = muertes + 1;
  if (rung > ultimo) {
    return { ...base, rung, degradedByDeath: true, exhausted: true };
  }
  return { ...ESCALERA[rung], ...base, rung, degradedByDeath: true, exhausted: false };
}

const MINIMO_PARA_CONTAR_MS = 1000;

let _quitaOyentes = null;

function ponOyentesDeSalida() {
  if (_quitaOyentes || typeof window === 'undefined') return;
  const marca = (limpia) => {
    const r = leeRegistro();
    if (!r?.intento || r.intento.nonce !== nonceDePestana()) return;
    r.intento.salidaLimpia = limpia;
    escribeRegistro(r);
  };
  const alOcultar = (e) => { if (e?.persisted !== true) marca(true); };
  const alVolver  = ()  => marca(false);
  const alCambiarVisibilidad = () => {
    if (globalThis.document?.hidden === true) marca(true);
    else marca(false);
  };
  window.addEventListener('pagehide', alOcultar);
  window.addEventListener('pageshow', alVolver);
  globalThis.document?.addEventListener?.('visibilitychange', alCambiarVisibilidad);
  _quitaOyentes = () => {
    globalThis.document?.removeEventListener?.('visibilitychange', alCambiarVisibilidad);
    window.removeEventListener('pagehide', alOcultar);
    window.removeEventListener('pageshow', alVolver);
    _quitaOyentes = null;
  };
}

export function expectedArtifact(device, wasmPaths) {
  if (device === 'webgpu') return 'webgpu';
  if (device === 'wasm') return wasmPaths ? 'explicit' : 'plain';
  return null;
}

export function markAttempt(rung, ctx = {}) {
  const r = leeRegistro();
  if (!r) return null;
  const id = (globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`);
  r.intento = {
    rung, id,
    desde: ctx.desde === 'pre-pipeline' ? 'pre-pipeline' : 'pre-descarga',
    modelos: ctx.models ?? null, nonce: nonceDePestana(), salidaLimpia: false,
    artifact: ctx.artifact ?? null,
    executor: ctx.executor ?? null,
    empezoEn: Date.now(),
    carga: idDeCarga() };
  if (ctx.reintento) r.reintentoUsado = true;
  escribeRegistro(r);
  ponOyentesDeSalida();
  return id;
}

export function markSurvived(id) {
  const r = leeRegistro();
  if (!r) return;
  if (r.intento && r.intento.nonce && r.intento.nonce !== nonceDePestana()) return;
  if (id != null && r.intento?.id && r.intento.id !== id) return;
  r.intento = null;
  escribeRegistro(r);
  _quitaOyentes?.();
}

let _turnoVozOcupado = false;
let _esperanTurnoVoz = [];
let _generacionColaVoz = 0;

function _pasaTurnoVoz() {
  while (_esperanTurnoVoz.length) {
    const siguiente = _esperanTurnoVoz.shift();
    if (!siguiente.cancelada) { siguiente.dar(); return; }
  }
  _turnoVozOcupado = false;
}

function turnoDeCargaDeVoz({ signal = null, onPending } = {}) {
  return new Promise((resolve, reject) => {
    const cancelada = () => {
      const err = new Error('KodecTranscriber disposed while waiting for another speech load');
      err.porCierre = true;
      return err;
    };
    if (signal?.aborted) { reject(cancelada()); return; }
    const generacion = _generacionColaVoz;
    const entrega = () => {
      let suelto = false;
      resolve(() => {
        if (suelto || generacion !== _generacionColaVoz) return;
        suelto = true;
        _pasaTurnoVoz();
      });
    };
    if (!_turnoVozOcupado) { _turnoVozOcupado = true; entrega(); return; }
    const entrada = {
      cancelada: false,
      dar: () => { signal?.removeEventListener?.('abort', alAbortar); entrega(); },
    };
    const alAbortar = () => { entrada.cancelada = true; reject(cancelada()); };
    signal?.addEventListener?.('abort', alAbortar, { once: true });
    _esperanTurnoVoz.push(entrada);
    onPending?.();
  });
}

export function saveVideoVeto({ executor, stallMs = null, latencyMs = null,
                                    reason = 'stall', baseFps = null,
                                    model = null, magnitude = null }) {
  const r = leeRegistro();
  if (!r) return;
  const anotaPeorLatencia = (ms) => {
    if (ms === null) return;
    if (magnitude === 'deviceCostMs') r.worstDeviceCostMs = Math.max(r.worstDeviceCostMs ?? 0, ms);
    else                              r.worstLatencyMs    = Math.max(r.worstLatencyMs ?? 0, ms);
  };
  const navegador = mayorDelNavegador();
  if (!navegador) {
    console.warn('[kodec] transcription cost more than is tolerable here, but this browser\'s '
      + 'user-agent declares no recognisable version, so the veto could never expire on an update. It '
      + 'is not stored: an eternal veto is worse than none. Transcription is switched off for this '
      + 'session and will be retried in the next one.');
    if (stallMs    !== null) r.worstStallMs    = Math.max(r.worstStallMs ?? 0, stallMs);
    anotaPeorLatencia(latencyMs);
    escribeRegistro(r);
    return;
  }
  r.veto = { executor, navegador, reason };
  if (model !== null) r.veto.model = model;
  r.veto.atEpochMs = Date.now();
  if (magnitude !== null) r.veto.magnitude = magnitude;
  if (baseFps !== null) r.veto.baseFps = baseFps;
  if (reason !== 'latency' && baseFps !== null && tolerableStallMs(baseFps) === 0) {
    r.veto.provisional = true;
  }
  if (reason === 'latency') r.veto.latencyMs = latencyMs;
  else                       r.veto.stallMs    = stallMs;
  if (stallMs    !== null) r.worstStallMs    = Math.max(r.worstStallMs ?? 0, stallMs);
  anotaPeorLatencia(latencyMs);
  escribeRegistro(r);
}

export function recordWorstMeasurement({ stallMs = null, latencyMs = null, deviceCostMs = null }) {
  const r = leeRegistro();
  if (!r) return;
  let cambio = false;
  if (stallMs !== null && stallMs > (r.worstStallMs ?? 0)) { r.worstStallMs = stallMs; cambio = true; }
  if (latencyMs !== null && latencyMs > (r.worstLatencyMs ?? 0)) {
    r.worstLatencyMs = latencyMs; cambio = true;
  }
  if (deviceCostMs !== null && deviceCostMs > (r.worstDeviceCostMs ?? 0)) {
    r.worstDeviceCostMs = deviceCostMs; cambio = true;
  }
  if (cambio) escribeRegistro(r);
}

function vetoPublico(v) {
  if (!v) return null;
  return { executor: v.executor, browser: v.navegador, reason: v.reason,
           stallMs: v.stallMs, latencyMs: v.latencyMs,
           baseFps: v.baseFps, provisional: v.provisional === true,
           model: v.model, atEpochMs: v.atEpochMs, magnitude: v.magnitude };
}

export function videoVeto(executor, { fps = null } = {}) {
  const r = leeRegistro();
  if (!r?.veto) return null;
  if (r.veto.executor !== executor) return null;
  if (r.veto.provisional === true && fps !== null && tolerableStallMs(fps) > 0) return null;
  const ahora = mayorDelNavegador();
  if (!r.veto.navegador || !ahora) return null;
  if (r.veto.navegador !== ahora) return null;
  return vetoPublico(r.veto);
}

const PATRONES_DE_VERSION = [
  /CriOS\/(\d+)/, /FxiOS\/(\d+)/, /EdgiOS\/(\d+)/, /Edg\/(\d+)/,
  /SamsungBrowser\/(\d+)/, /Chrome\/(\d+)/, /Firefox\/(\d+)/,
  /Version\/(\d+)/,
];

function mayorDelNavegador() {
  const ua = globalThis.navigator?.userAgent ?? '';
  for (const patron of PATRONES_DE_VERSION) {
    const m = ua.match(patron);
    if (m) return m[1];
  }
  return null;
}

export function forgetMemoryLimit() {
  const s = almacen();
  try { s?.removeItem(CLAVE_REGISTRO); } catch {   }
  _quitaOyentes?.();
}

function retiraVetoProvisionalCaducado(fps) {
  if (!(tolerableStallMs(fps) > 0)) return null;
  const r = leeRegistro();
  if (!r?.veto || r.veto.provisional !== true) return null;
  const previo = vetoPublico(r.veto);
  r.veto = null;
  escribeRegistro(r);
  return previo;
}

export function forgetVideoVeto() {
  const r = leeRegistro();
  if (!r) return null;
  const previo = r.veto ?? null;
  if (previo === null) return null;
  r.veto = null;
  escribeRegistro(r);
  return vetoPublico(previo);
}

export function pickSpeechModel(device, ctx = {}) {
  const seguro = safeConfiguration(ctx);
  if (seguro.exhausted) {
    return { model: null, dtype: null, exhausted: true, rung: seguro.rung,
             degradedByDeath: true, retryBecauseLighter: false,
             why: 'the ladder is exhausted: every configuration killed the tab here' };
  }
  const why = seguro.retryBecauseLighter
    ? `rung ${seguro.rung} again: the previous death happened with more MediaPipe models loaded `
      + 'than are loaded now, so the peak is not the same. Retried once'
    : seguro.degradedByDeath
      ? `rung ${seguro.rung}: an earlier load killed the tab on this device, so it steps down to `
        + `${seguro.weightsMb} MB of weights`
      : `${device}: ${seguro.model.split('/').pop()}/${seguro.dtype}, ${seguro.weightsMb} MB of weights`;
  return { model: seguro.model, dtype: seguro.dtype, why, exhausted: false,
           rung: seguro.rung, degradedByDeath: seguro.degradedByDeath,
           retryBecauseLighter: seguro.retryBecauseLighter };
}

export function plainArtifactFrom(rutas) {
  const MARCAS_CON_EJECUTOR = ['.asyncify.', '.jsep.', '.jspi.'];
  const PATRON_MARCA = /ort-wasm-simd-threaded\.([a-z0-9]+)\.(?:wasm|mjs)/i;
  const MARCAS_CONOCIDAS = new Set(MARCAS_CON_EJECUTOR.map((m) => m.slice(1, -1)));
  if (!rutas || typeof rutas !== 'object') return null;
  const salida = {};
  let derivadoAlgo = false;
  for (const clave of Object.keys(rutas)) {
    const valor = rutas[clave];
    salida[clave] = valor;
    if (typeof valor !== 'string') continue;
    let coincide = false;
    for (const marca of MARCAS_CON_EJECUTOR) {
      if (valor.includes(marca)) { salida[clave] = valor.replace(marca, '.'); derivadoAlgo = true; coincide = true; break; }
    }
    if (coincide) continue;
    const m = valor.match(PATRON_MARCA);
    if (m && !MARCAS_CONOCIDAS.has(m[1].toLowerCase())) {
      console.warn('[kodec] the onnxruntime artefact at "' + valor + '" carries an unknown executor '
        + 'marker ("' + m[1] + '"); the plain-binary fix has NOT been applied. onnxruntime may '
        + 'have renamed the artefact again -it has done so three times-; check '
        + 'MARCAS_CON_EJECUTOR inside plainArtifactFrom().');
    }
  }
  return derivadoAlgo ? salida : null;
}

export function runtimeForDevice(device, versionOrt = ORT_VERSION) {
  if (device !== 'webgpu') return null;
  if (!jspiUsable()) return null;
  const base = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${versionOrt}/dist/`;
  return {
    mjs:  `${base}ort-wasm-simd-threaded.jspi.mjs`,
    wasm: `${base}ort-wasm-simd-threaded.jspi.wasm`,
    variante: 'jspi',
  };
}

export function hasJspi() {
  try {
    return typeof WebAssembly?.Suspending === 'function'
        && typeof WebAssembly?.promising === 'function';
  } catch { return false; }
}

function esWebKit() {
  const v = globalThis.navigator?.vendor;
  if (typeof v !== 'string') return null;
  return v === 'Apple Computer, Inc.';
}

export function jspiUsable() {
  return hasJspi() && esWebKit() === false;
}

function jspiRetenidoPor() {
  if (!hasJspi()) return null;
  const w = esWebKit();
  return w === true ? 'webkit' : (w === null ? 'no-window' : null);
}

function prefetchRetenidoPor() {
  const w = esWebKit();
  return w === true ? 'webkit' : (w === null ? 'no-window' : null);
}

function wasmPathsParaEsteMotor(wasmPaths, device = null) {
  if (typeof wasmPaths === 'string' && wasmPaths) {
    const pareja = (marca) => ({ mjs: wasmPaths + 'ort-wasm-simd-threaded' + marca + '.mjs',
                                 wasm: wasmPaths + 'ort-wasm-simd-threaded' + marca + '.wasm' });
    if (esWebKit() === true || device === 'wasm') return { rutas: pareja(''), convertidas: true, variante: 'plain' };
    if (device === 'webgpu' && jspiUsable()) return { rutas: pareja('.jspi'), convertidas: true, variante: 'jspi' };
  }
  return { rutas: wasmPaths ?? null, convertidas: false, variante: null };
}

async function ficheroDeRuntimeQueFalta(rutas) {
  const urls = [_urlAbsoluta(rutas.mjs), _urlAbsoluta(rutas.wasm)];
  if (globalThis.navigator?.onLine === false) return null;
  let cache = null;
  try { cache = await globalThis.caches?.open?.(TF420.cacheKey); } catch {   }
  const estados = await Promise.all(urls.map(async (url) => {
    try { if (await cache?.match?.(url)) return null; } catch {   }
    try { return (await fetch(url, { method: 'HEAD' })).status; } catch { return null; }
  }));
  const i = estados.findIndex((st) => st === 404 || st === 410);
  return i < 0 ? null : { url: urls[i], status:   (estados[i]) };
}

function errorDeRuntimeQueFalta(prefijo, variante, falta) {
  const nombre = variante === 'jspi' ? 'ort-wasm-simd-threaded.jspi.{mjs,wasm}' : 'ort-wasm-simd-threaded.{mjs,wasm}';
  const err = new Error('KodecTranscriber: wasmPaths is a text prefix ("' + prefijo + '"), so Kodec requests '
    + 'the onnxruntime build it uses on this device under it: ' + nombre + ' ('
    + (variante === 'jspi' ? 'WebGPU through JSPI' : 'the plain CPU build') + '). ' + falta.url
    + ' answered HTTP ' + falta.status + '. Serve those two files under the prefix (they ship in '
    + 'onnxruntime-web@' + ORT_VERSION + '/dist/), or pass wasmPaths as an object { mjs, wasm }.');
  err.code = 'stt-runtime-missing';
  err.url = falta.url;
  err.status = falta.status;
  err.variant = variante;
  err.wasmPaths = prefijo;
  return err;
}

function degradaPorFaltaDeJspi(executor, wasmPaths) {
  if (executor !== 'webgpu') return false;
  if (esWebKit() === true) return true;
  return !wasmPaths && runtimeForDevice('webgpu') === null;
}

const DTYPE_REQUIRED_MESSAGE =
  'an explicit model over WASM needs an explicit dtype: Kodec will not guess the quantisation of '
  + 'a model it does not know, and the universal fallback (fp32) is 4x the weights of a quantised '
  + 'export — enough to reload the tab on a phone without WebGPU. Pass the dtype your model '
  + 'exports; q4 is the one Kodec uses for whisper-base.';

function needsExplicitDtype(effectiveExecutor, model, dtype) {
  return effectiveExecutor === 'wasm'
      && typeof model === 'string' && model.length > 0
      && !(typeof dtype === 'string' && dtype.length > 0);
}

export async function pickDevice() {
  try { if (navigator.gpu && await navigator.gpu.requestAdapter()) return 'webgpu'; } catch (_) {}
  return 'wasm';
}

export function gpuViaWebgl() {
  let vendor = null, renderer = null;
  try {
    const lienzo = globalThis.document?.createElement?.('canvas');
    const gl = lienzo?.getContext('webgl2') ?? lienzo?.getContext('webgl');
    if (gl) {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      vendor   = dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL)   : gl.getParameter(gl.VENDOR);
      renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    }
  } catch {   }
  const gpu = /Xclipse/i.test(renderer ?? '') ? 'xclipse'
            : /Adreno/i.test(renderer ?? '') ? 'adreno'
            : /Mali/i.test(renderer ?? '') ? 'mali'
            : /PowerVR|Imagination/i.test(renderer ?? '') ? 'powervr'
            : /Apple/i.test(renderer ?? '') ? 'apple'
            : renderer ? 'other' : null;
  const whyNoAdapter = gpu === 'xclipse'
    ? 'Samsung Xclipse GPUs are not yet qualified in the Chrome vendor list '
      + '(webgpu_blocklist_impl.cc, reason AndroidLimitedSupport). This is not a device failure: it '
      + 'declares more than enough Vulkan, and the code that allows them is already in Chromium '
      + 'main, and this device will gain transcription on a browser update without Kodec changing '
      + 'anything: the gate is recomputed every session.'
    : gpu === 'adreno' || gpu === 'mali'
      ? `${gpu} GPUs are qualified in Chrome over Vulkan since 121, so having no adapter here is `
        + 'unexpected: check whether the Android is older than 12, or whether the browser is not '
        + 'Chrome.'
      : gpu === 'powervr'
        ? 'PowerVR GPUs need Android 16 or newer over Vulkan (Chrome 139+).'
        : null;
  return { vendor, renderer, gpu, whyNoAdapter };
}

export const STALL_TICK_MS = 250;

export function stallMeter(tickMs = STALL_TICK_MS) {
  let ultimo = performance.now(), peor = 0, oculta = 0, vecesOculta = 0, parado = false;
  const oculto = () => globalThis.document?.hidden === true;
  const alCambiar = () => { if (oculto()) vecesOculta++; ultimo = performance.now(); };
  globalThis.document?.addEventListener?.('visibilitychange', alCambiar);
  const t = setInterval(() => {
    const ahora = performance.now();
    if (oculto()) oculta += ahora - ultimo;
    else peor = Math.max(peor, ahora - ultimo);
    ultimo = ahora;
  }, tickMs);
  t?.unref?.();
  return {
    async cierra() {
      if (parado) return;
      await new Promise((r) => setTimeout(r, tickMs + 50));
      clearInterval(t);
      globalThis.document?.removeEventListener?.('visibilitychange', alCambiar);
      parado = true;
    },
    get worstMs() { return vecesOculta > 0 || oculta > tickMs * 2 ? null : Math.round(peor); },
    get ocultaMs() { return Math.round(oculta); },
  };
}

export const PULSE_WINDOW_SEC = 10;
export const PULSE_MIN_FPS     = 8;

export const TOLERABLE_LATENCY_MS = 11000;

export function judgeWithHysteresis(history, exceeded) {
  history.push(exceeded);
  if (history.length > 3) history.shift();
  const cuantos = history.filter(Boolean).length;
  return { exceeded: cuantos, outOf: history.length, veto: cuantos >= 2 };
}

export function tolerableStallMs(fps) {
  if (!(fps > 0)) return null;
  return Math.max(0, Math.round(PULSE_WINDOW_SEC * 1000 * (1 - PULSE_MIN_FPS / fps)));
}

export const REPETITION_MIN_TOKENS = 48;
export const REPETITION_MIN_COVERAGE = 0.5;
export const REPETITION_MAX_N = 12;

export function detectRepetitionLoop(text, {
  minTokens = REPETITION_MIN_TOKENS, minCoverage = REPETITION_MIN_COVERAGE, maxN = REPETITION_MAX_N,
} = {}) {
  if (typeof text !== 'string' || !text) return null;
  const t = text.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ').split(/\s+/).filter(Boolean);
  if (t.length < minTokens) return null;
  let mejor = null;
  for (let n = 1; n <= maxN; n++) {
    for (let i = 0; i + n <= t.length; i++) {
      const u = t.slice(i, i + n).join(' ');
      let runs = 1, j = i + n;
      while (j + n <= t.length && t.slice(j, j + n).join(' ') === u) { runs++; j += n; }
      const tokens = runs * n;
      if (runs < 2 || tokens < minTokens) continue;
      const coverage = tokens / t.length;
      if (coverage < minCoverage) continue;
      if (!mejor || tokens > mejor.tokens) mejor = { unit: u, n, runs, tokens, coverage };
    }
  }
  return mejor;
}

export function resolveCaptureRoute(preferencia = 'auto') {
  if (typeof OffscreenCanvas === 'undefined') return null;
  const hayMstp = 'MediaStreamTrackProcessor' in globalThis;
  const hayRvfc = typeof HTMLVideoElement !== 'undefined'
    && typeof HTMLVideoElement.prototype?.requestVideoFrameCallback === 'function';
  if (preferencia === 'mstp') return hayMstp ? 'mstp' : null;
  if (preferencia === 'rvfc') return hayRvfc ? 'rvfc' : null;
  if (hayMstp) return 'mstp';
  if (hayRvfc) return 'rvfc';
  return null;
}

export async function capabilities(opts = {}) {
  const k = opts.kodec ?? null;
  const ruta = resolveCaptureRoute(opts.capture ?? k?.captureQuality?.capture ?? 'auto');
  const wasmPaths = opts.wasmPaths ?? null;
  const t = await canTranscribe({
    device: opts.device ?? null, model: opts.model ?? null,
    models: opts.models ?? (k ? k.models : null),
    allowWasmWorker: opts.allowWasmWorker ?? false,
    wasmPaths,
    fps: opts.fps ?? k?.captureQuality?.fps ?? null,
    dtype: opts.dtype ?? null,
  });
  const cq = k?.captureQuality ?? null;
  const blocker = ruta === null ? 'no-capture-route'
    : (globalThis.isSecureContext === false ? 'no-secure-context' : t.blocker);
  const effectiveExecutor = blocker !== null ? null : t.effectiveExecutor;
  return {
    version: KPN_WIRE_VERSION,
    secureContext: globalThis.isSecureContext !== false,
    capture: {
      route: ruta,
      offscreenCanvas: typeof OffscreenCanvas !== 'undefined',
      mstp: 'MediaStreamTrackProcessor' in globalThis,
      rvfc: typeof HTMLVideoElement !== 'undefined'
        && typeof HTMLVideoElement.prototype?.requestVideoFrameCallback === 'function',
    },
    video: cq ? { fps: cq.fps, delegate: cq.delegate, dropped: cq.droppedTotal } : null,
    transcription: {
      possible: blocker === null,
      blocker,
      executor: t.executor, model: t.model, dtype: t.dtype, weightsMb: t.weightsMb,
      rung: t.rung, rungs: t.rungs, degraded: t.degradedByDeath,
      exhausted: t.exhausted, why: t.message,
      jspi: hasJspi(),
      runtimeOrt: effectiveExecutor === 'webgpu' ? (runtimeForDevice('webgpu')?.variante ?? null) : null,
      jspiHeldBack: jspiRetenidoPor() !== null,
      jspiHeldBackBecause: jspiRetenidoPor(),
      speechPrefetchHeldBack: prefetchRetenidoPor(),
      vetoProvisional: blocker === 'video-cost-veto' && t.vetoProvisional === true,
      effectiveExecutor,
      executorAfterVeto: blocker === 'video-cost-veto' ? (t.executorAfterVeto ?? null) : null,
      artifactItWouldUse: blocker !== null ? null : t.artifactItWouldUse,
      ...(t.blocker === 'no-webgpu' ? { gpu: gpuViaWebgl() } : {}),
      learningAvailable: almacen() !== null,
      riskAccepted: blocker !== null ? null : (t.riskAccepted ?? null),
      ...(t.vetoReason ? { vetoReason: t.vetoReason } : {}),
    },
    ...(() => {
      const p = pageLanguage(opts.validLanguages ?? null);
      return { language: p, languageSource: p ? 'page' : 'autodetect' };
    })(),
    decided: true,
    verified: cq !== null && cq.fps !== null,
  };
}

export async function canTranscribe(opts = {}) {
  const t =   (await puertaDeVoz(opts));
  const wasmPaths = opts.wasmPaths ?? null;
  const effectiveExecutor = t.blocker !== null ? null
    : (degradaPorFaltaDeJspi(t.executor, wasmPaths) ? 'wasm' : t.executor);
  const abriria = t.executor === 'webgpu' || !!opts.allowWasmWorker;
  const executorAfterVeto = t.blocker === 'video-cost-veto' && t.vetoProvisional === true && abriria
    ? (degradaPorFaltaDeJspi(t.executor, wasmPaths) ? 'wasm' : t.executor) : null;
  return { ...t, vetoProvisional: t.vetoProvisional === true, effectiveExecutor, executorAfterVeto,
           artifactItWouldUse: expectedArtifact(effectiveExecutor, wasmPaths) };
}

async function puertaDeVoz({ device = null, model = null, models = null,
                             allowWasmWorker = false, wasmPaths = null,
                             fps = null, dtype = null } = {}) {
  const seguro = safeConfiguration({ models });
  const explicitoModelo = typeof model === 'string' && model.length > 0;
  const comun = {
    rung: seguro.rung, rungs: seguro.rungs, exhausted: seguro.exhausted,
    degradedByDeath: seguro.degradedByDeath,
    model: explicitoModelo ? model : (seguro.model ?? null),
    dtype: (typeof dtype === 'string' && dtype.length > 0)
      ? dtype : (explicitoModelo ? null : (seguro.dtype ?? null)),
    weightsMb: explicitoModelo ? null : (seguro.weightsMb ?? null),
    modelExplicit: explicitoModelo,
  };
  if (seguro.exhausted && !explicitoModelo) {
    return { ...comun, possible: false, blocker: 'ladder-exhausted', executor: null,
             explicit: false,
             message: 'every verified speech configuration has killed the tab while loading on '
                    + 'this device, so it is not attempted again. Video capture is unaffected. '
                    + 'forgetMemoryLimit() retries from scratch.' };
  }
  const candidato = device ?? await pickDevice();
  const efectivoParaDtype = degradaPorFaltaDeJspi(candidato, wasmPaths) ? 'wasm' : candidato;
  if (needsExplicitDtype(efectivoParaDtype, model, dtype)) {
    return { ...comun, possible: false, blocker: 'dtype-required', executor: efectivoParaDtype,
             explicit: !!device, message: DTYPE_REQUIRED_MESSAGE };
  }
  if (device) {
    return { ...comun, possible: true, blocker: null, executor: device, explicit: true,
             message: null };
  }
  const executor = candidato;
  const efectivo = degradaPorFaltaDeJspi(executor, wasmPaths) ? 'wasm' : executor;
  const veto = videoVeto(efectivo, { fps }) ?? videoVeto(executor, { fps });
  if (veto) {
    const caduca = 'The veto expires on an executor change or a browser update; '
                 + 'forgetVideoVeto() lifts it now (NOT forgetMemoryLimit(), which also erases what '
                 + 'this device learned about its memory).';
    return { ...comun, possible: false, blocker: 'video-cost-veto', executor,
             explicit: false, vetoReason: veto.reason, vetoProvisional: veto.provisional === true,
             message: veto.reason === 'latency'
               ? (veto.magnitude === 'deviceCostMs'
                   ? `on this device producing the text for one utterance cost ${veto.latencyMs} ms `
                     + '(excluding time queued; the total wait is longer when utterances pile up), '
                     + `above the ${TOLERABLE_LATENCY_MS} ms that are tolerated. `
                   : veto.magnitude === 'latencyMs'
                   ? `on this device the text took ${veto.latencyMs} ms to arrive after the person `
                     + `stopped speaking, above the ${TOLERABLE_LATENCY_MS} ms that are tolerated. `
                   : `on this device transcription cost ${veto.latencyMs} ms per utterance, above the `
                     + `${TOLERABLE_LATENCY_MS} ms that are tolerated (this veto predates 4.0.0 and `
                     + 'did not record which magnitude it judged). ')
                 + 'The video was intact: what is useless is text arriving so late that the session '
                 + `closes without it. ${caduca}`
               : `on this device transcription stopped the video for ${veto.stallMs} ms per `
                 + 'utterance, more than heart rate tolerates without losing its 10 s window. '
                 + `Capture keeps working normally. ${caduca}` };
  }
  if (almacen() === null && efectivo !== 'webgpu') {
    return { ...comun, possible: false, blocker: 'no-memory-to-learn', executor,
             explicit: false,
             message: 'this browser stores nothing (private mode or blocked storage), so if loading '
                    + 'the model kills the tab there is nowhere to record it and it would happen again '
                    + 'every session. Over WebGPU it would still be attempted —no tab is known to have '
                    + 'died there— but on this device the inference would end up in WASM, '
                    + 'which is where all of them are. Video works normally.' };
  }
  if (executor !== 'webgpu' && allowWasmWorker) {
    return { ...comun, possible: true, blocker: null, executor, explicit: false,
             riskAccepted: 'allowWasmWorker',
             message: 'transcribing without WebGPU because the integrator asked for it with '
                    + 'allowWasmWorker. The inference runs in a Worker, so video capture does NOT '
                    + 'stop: on a phone without WebGPU, stalls stay at 300-350 ms while inferences '
                    + 'take 15,100-20,900 ms. What it costs is LATENCY: the text can arrive 21,000-25,100 ms '
                    + 'after the person spoke. With short utterances the inferences drop to '
                    + '9,000-13,000 ms; the decoder scales with the tokens it emits, so the more someone '
                    + 'says, the longer it takes. And the risk you accept is the first attempt: on one '
                    + 'phone without a WebGPU adapter, loading the weights in the Worker lost the tab '
                    + 'four times out of four, while another phone without an adapter loaded them fine '
                    + 'four times, so no adapter does not imply dying — it implies it is unknown. If it '
                    + 'dies here, the ladder remembers and does not retry.' };
  }
  if (executor !== 'webgpu') {
    return { ...comun, possible: false, blocker: 'no-webgpu', executor, explicit: false,
             message: 'local transcription is reserved for devices with usable WebGPU, and the '
                    + 'reason is NOT that WASM is unworkable: inside a worker the inference does not '
                    + 'touch the video — on a phone without WebGPU, inferences of 9,000-13,000 ms with zero '
                    + 'capture stalls. What is being reserved is the memory headroom for loading the '
                    + 'weights, and the evidence is split: of two phones without an adapter that loaded '
                    + 'them this way, one loaded fine and the other lost the tab four times out of '
                    + 'four. That memory is the cause is a READING of that death, not something '
                    + 'demonstrated, because iOS exposes no instrument to measure it. Not risking it '
                    + 'is preferred because a dead tab takes the video with it, and video is the '
                    + 'guaranteed service. Having an adapter is a hint of headroom, not a technical '
                    + 'requirement, and it is recomputed every session: no device is marked, and some '
                    + 'devices gain transcription once their browser qualifies their GPU. Capture '
                    + 'keeps working normally. To transcribe anyway, pass allowWasmWorker: true — it '
                    + 'relaxes only this capability check and keeps the memory ladder and the '
                    + 'video-cost veto.' };
  }
  return { ...comun, possible: true, blocker: null, executor, explicit: false, message: null };
}

export async function decode16kMono(arrayBuffer) {
  const ctx = new OfflineAudioContext(1, 1, 16000);
  const ab  = await ctx.decodeAudioData(arrayBuffer);
  if (ab.numberOfChannels === 1) return ab.getChannelData(0);
  const a = ab.getChannelData(0), b = ab.getChannelData(1), m = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) m[i] = (a[i] + b[i]) / 2;
  return m;
}

const _ANOTACIONES = new Set([
  'music', 'applause', 'laughter', 'laughs', 'silence', 'inaudible', 'noise', 'static',
  'sighs', 'coughs', 'coughing', 'clears throat', 'sneezes', 'footsteps', 'crying',
  'blank audio', 'no audio', 'speaking foreign language', 'foreign', 'chuckles', 'sniffles',
  'música', 'musica', 'aplausos', 'risas', 'risa', 'silence', 'ruido', 'inaudible',
  'suspiro', 'suspira', 'tos', 'llanto', 'pasos', 'se ríe', 'se rie',
  'musik', 'musique', 'musica', 'música de fundo', 'muzică', 'muzyka', 'музыка', 'смех',
  'аплодисменты', '음악', '박수', '音楽', '拍手', '音乐', '掌声', 'موسيقى',
  'applaudissements', 'rires', 'lachen', 'applaus', 'risate', 'applausi',
]);


export function pageLanguage(validLanguages = null) {
  const cand = [];
  if (typeof document !== 'undefined') {
    const l = document.documentElement?.lang;
    if (l) cand.push(l);
  }
  if (typeof navigator !== 'undefined') {
    if (navigator.language) cand.push(navigator.language);
    for (const l of navigator.languages ?? []) cand.push(l);
  }
  for (const bruto of cand) {
    const corto = String(bruto).toLowerCase().split(/[-_]/)[0];
    if (!corto) continue;
    if (!validLanguages || validLanguages.has(corto)) return corto;
  }
  return null;
}


const STALL_MS_POR_DEFECTO = 20000;

export function normalizeLoadLimits(limits) {
  const l = limits ?? {};
  if (typeof l !== 'object') {
    throw new TypeError('Kodec: load limits must be an object { signal, timeoutMs, stallMs }');
  }
  const ms = (nombre, v, defecto) => {
    if (v === undefined || v === null) return defecto;
    if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
      throw new TypeError(`Kodec: ${nombre} must be a positive number of milliseconds, or null `
        + `(got ${typeof v === 'string' ? JSON.stringify(v) : String(v)})`);
    }
    return v;
  };
  const signal = l.signal ?? null;
  if (signal !== null && (typeof signal !== 'object' || typeof signal.aborted !== 'boolean'
                          || typeof signal.addEventListener !== 'function')) {
    throw new TypeError('Kodec: signal must be an AbortSignal');
  }
  return { signal, timeoutMs: ms('timeoutMs', l.timeoutMs, null),
           stallMs: ms('stallMs', l.stallMs, STALL_MS_POR_DEFECTO) };
}

function errorDeCarga(code) {
  const err =   (new Error(code === 'load-timeout'
    ? 'Kodec: loading did not finish within timeoutMs'
    : 'Kodec: loading was aborted through its signal'));
  err.code = code;
  return err;
}

export function withLoadLimits(promesa, { signal = null, timeoutMs = null, onAbandon } = {}) {
  if (!signal && timeoutMs == null) return promesa;
  promesa.catch(() => {   });
  return new Promise((resolve, reject) => {
    let hecho = false;
    let reloj = null;
    const limpia = () => {
      if (reloj !== null) clearTimeout(reloj);
      signal?.removeEventListener?.('abort', alAbortar);
    };
    const abandona = (code) => {
      if (hecho) return;
      hecho = true;
      limpia();
      try { onAbandon?.(code); } catch {   }
      reject(errorDeCarga(code));
    };
    const alAbortar = () => abandona('load-aborted');
    if (signal?.aborted) { abandona('load-aborted'); return; }
    signal?.addEventListener?.('abort', alAbortar, { once: true });
    if (timeoutMs != null) reloj = setTimeout(() => abandona('load-timeout'), timeoutMs);
    promesa.then((v) => { if (hecho) return; hecho = true; limpia(); resolve(v); },
                 (e) => { if (hecho) return; hecho = true; limpia(); reject(e); });
  });
}

const ETAPAS_VOZ = ['stt-library', 'stt-weights', 'stt-runtime', 'stt-session', 'vad'];

const ETAPA_BYTES_CADA_MS = 200;

export function makeStageTracker({ emit, stallMs = STALL_MS_POR_DEFECTO,
                                   now = () => (globalThis.performance ?? Date).now(),
                                   setTimer = (fn, ms) => setTimeout(fn, ms),
                                   clearTimer = (id) => clearTimeout(id) }) {
  const etapas = new Map();
  let cerrado = false;
  const TERMINALES = new Set(['done', 'failed', 'skipped']);
  const detalle = (e) => {
    const d = { stage: e.stage };
    if (e.parent) d.parent = e.parent;
    d.status = e.status;
    if (e.status === 'failed' && e.reason) d.reason = e.reason;
    if (e.status === 'skipped' && e.blocker) d.blocker = e.blocker;
    if (e.status === 'pending' && e.pending) d.pending = e.pending;
    d.ms = e.t0 === null ? null : Math.round((e.t1 ?? now()) - e.t0);
    d.bytes = e.bytes;
    d.total = e.total;
    d.source = e.source;
    return d;
  };
  const emite = (e) => { if (cerrado) return; e.ultimoEmitido = now(); try { emit(detalle(e)); } catch {   } };
  const de = (stage) => {
    let e = etapas.get(stage);
    if (!e) {
      e = { stage, parent: null, status: null, reason: null, blocker: null, pending: null,
            t0: null, t1: null, bytes: null, total: null, source: 'unknown', reloj: null, ultimoEmitido: -Infinity };
      etapas.set(stage, e);
    }
    return e;
  };
  const paraReloj = (e) => { if (e.reloj !== null) { clearTimer(e.reloj); e.reloj = null; } };
  const armaReloj = (e) => {
    paraReloj(e);
    if (cerrado || stallMs == null || TERMINALES.has(e.status)) return;
    e.reloj = setTimer(() => {
      e.reloj = null;
      if (cerrado || e.status !== 'running') return;
      e.status = 'stalled';
      emite(e);
    }, stallMs);
  };
  const aplica = (e, extra) => {
    if (!extra) return;
    for (const k of ['parent', 'reason', 'blocker', 'pending', 'source']) if (extra[k] !== undefined) e[k] = extra[k];
    if (extra.total !== undefined) e.total = extra.total;
    if (extra.bytes !== undefined) e.bytes = extra.bytes;
  };
  return {
    set(stage, status, extra) {
      if (cerrado) return;
      const e = de(stage);
      aplica(e, extra);
      if (status === 'running' && e.t0 === null) e.t0 = now();
      if (status !== 'pending') e.pending = null;
      e.status = status;
      if (TERMINALES.has(status)) { paraReloj(e); e.t1 = now(); }
      else e.t1 = null;
      emite(e);
    },
    bytes(stage, loaded, total) {
      if (cerrado) return;
      const e = de(stage);
      if (TERMINALES.has(e.status)) return;
      e.bytes = loaded;
      if (total !== undefined) e.total = total ?? null;
      const estaba = e.status;
      if (e.t0 === null) e.t0 = now();
      if (estaba !== 'running') { e.status = 'running'; emite(e); }
      else if (now() - e.ultimoEmitido >= ETAPA_BYTES_CADA_MS) emite(e);
      armaReloj(e);
    },
    watch(stage) { if (!cerrado) armaReloj(de(stage)); },
    done(stage, extra) { this.set(stage, 'done', extra); },
    fail(stage, reason, extra) { this.set(stage, 'failed', { ...extra, reason }); },
    skip(stage, blocker, extra) { this.set(stage, 'skipped', { ...extra, blocker }); },
    snapshot() {
      const r = {};
      for (const [k, e] of etapas) if (e.status !== null) r[k] = detalle(e);
      return r;
    },
    dispose() { cerrado = true; for (const e of etapas.values()) paraReloj(e); },
  };
}

function origenDeDescarga(url) {
  let entrada = null;
  try { entrada = globalThis.performance?.getEntriesByName?.(url)?.at?.(-1) ?? null; } catch { entrada = null; }
  if (!entrada) return 'unknown';
  if (entrada.transferSize > 0) return 'network';
  if (entrada.transferSize === 0 && entrada.decodedBodySize > 0) return 'cache';
  return 'unknown';
}

export async function downloadModelAsset(url, { signal, alBytes, integrity }) {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`Kodec: could not download the model ${url}: HTTP ${r.status}`);
  const largo = Number(r.headers?.get?.('content-length'));
  const total = Number.isFinite(largo) && largo > 0 && !r.headers?.get?.('content-encoding') ? largo : null;
  if (!r.body?.getReader) {
    const todo = new Uint8Array(await r.arrayBuffer());
    alBytes(todo.length, total);
    return compruebaIntegridad(url, todo, integrity);
  }
  const lector = r.body.getReader();
  const trozos = [];
  let n = 0;
  for (;;) {
    const { done, value } = await lector.read();
    if (done) break;
    trozos.push(value);
    n += value.length;
    alBytes(n, total);
  }
  const todo = new Uint8Array(n);
  let o = 0;
  for (const t of trozos) { todo.set(t, o); o += t.length; }
  return compruebaIntegridad(url, todo, integrity);
}

async function compruebaIntegridad(url, bytes, integrity) {
  if (!integrity) return bytes;
  const sutil = globalThis.crypto?.subtle;
  const dig = sutil ? new Uint8Array(await sutil.digest('SHA-384',   (bytes))) : null;
  let bin = '';
  if (dig) for (const x of dig) bin += String.fromCharCode(x);
  if (!dig || 'sha384-' + btoa(bin) !== integrity) {
    const e =   (new Error(`Kodec: the model ${url} does not match its integrity hash`));
    e.reason = 'integrity';
    throw e;
  }
  return bytes;
}

const CARAS_SIN_CONTEXTO = new WeakSet();

function lienzoVigilado() {
  const OC =   (globalThis).OffscreenCanvas;
  if (typeof OC !== 'function') return null;
  let lienzo;
  try { lienzo = new OC(1, 1); } catch { return null; }
  if (typeof lienzo?.addEventListener !== 'function') return null;
  let gl = null;
  try {
    gl = new OC(1, 1).getContext('webgl2');
    gl?.getExtension?.('WEBGL_lose_context')?.loseContext?.();
  } catch { gl = null; }
  if (!gl) return null;
  const vigia = { lienzo, cara: null, perdido: false };
  const alPerder = () => { vigia.perdido = true; if (vigia.cara) CARAS_SIN_CONTEXTO.add(vigia.cara); };
  lienzo.addEventListener('contextlost', alPerder);
  lienzo.addEventListener('webglcontextlost', alPerder);
  return vigia;
}

function cierraLandmarkers(r) {
  for (const m of [r?.face, r?.hand, r?.pose]) { try { m?.close?.(); } catch {   } }
}

function escuchaBloqueoCspDeWorker() {
  const doc =   (globalThis).document;
  if (typeof doc?.addEventListener !== 'function') return null;
  const r = { vista: false, retira: () => doc.removeEventListener?.('securitypolicyviolation', oye) };
  const oye = (ev) => {
    if (ev?.effectiveDirective === 'worker-src' && /^blob/i.test(String(ev?.blockedURI ?? ''))) r.vista = true;
  };
  doc.addEventListener('securitypolicyviolation', oye);
  return r;
}

function enlazaSenal(externa, propio) {
  if (!externa) return () => {};
  if (externa.aborted) { propio.abort(); return () => {}; }
  const alAbortar = () => propio.abort();
  externa.addEventListener?.('abort', alAbortar, { once: true });
  return () => externa.removeEventListener?.('abort', alAbortar);
}

function fallaAbiertas(tracker, etapas, reason) {
  const foto = tracker.snapshot();
  for (const st of etapas) {
    const e = foto[st];
    if (e && (e.status === 'running' || e.status === 'pending' || e.status === 'stalled')) tracker.fail(st, reason);
  }
}

async function precargaVoz(opc, { executor, limits, emit }) {
  const tracker = makeStageTracker({ emit, stallMs: limits.stallMs });
  const PRE = ['stt-library', 'stt-weights', 'stt-runtime'];
  try {
    tracker.skip('stt-session', 'not-requested');
    tracker.skip('vad', 'not-requested');
    const model = opc.model ?? ESCALERA[0].model;
    const dtype = opc.dtype ?? (opc.model ? null : ESCALERA[0].dtype);
    const files = dtype ? (LADDER_FILES[model + '|' + dtype] ?? null) : null;
    const urlLib = opc.transformersUrl ?? (opc.transformers ? null : TRANSFORMERS_URL);
    if (prefetchRetenidoPor() !== null || !files || !urlLib || typeof Worker === 'undefined'
        || typeof globalThis.caches === 'undefined') {
      for (const st of PRE) tracker.skip(st, 'unsupported');
      return 'skipped';
    }
    const dispositivo =   (executor ?? 'webgpu');
    const motor = opc.wasmPaths ? wasmPathsParaEsteMotor(opc.wasmPaths, dispositivo) : null;
    const rutas = _urlAbsoluta(motor ? motor.rutas : runtimeForDevice(dispositivo));
    let wasmPaths = rutas && typeof rutas === 'object' && rutas.wasm && rutas.mjs ? rutas : null;
    if (!wasmPaths) tracker.skip('stt-runtime', 'unsupported');
    let faltaRuntime = false;
    const escalon = ESCALERA.find((r) => r.model === model && r.dtype === dtype) ?? null;
    const espera = new AbortController();
    let suelta = null;
    let w = null;
    const termina = () => { try { w?.terminate(); } catch {   } w = null; suelta?.(); suelta = null; };
    const trabajo = (async () => {
      if (motor?.convertidas && wasmPaths) {
        tracker.set('stt-runtime', 'running');
        if (await ficheroDeRuntimeQueFalta(wasmPaths)) {
          tracker.fail('stt-runtime', 'network');
          faltaRuntime = true;
          wasmPaths = null;
        }
      }
      suelta = await turnoDeCargaDeVoz({ signal: espera.signal,
        onPending: () => tracker.set('stt-library', 'pending', { pending: 'another-load' }) });
      const url = URL.createObjectURL(new Blob([STT_WORKER_SRC], { type: 'application/javascript' }));
      try { w = new Worker(url, { type: 'module' }); } finally { URL.revokeObjectURL(url); }
      const worker = w;
      return await new Promise((res, rej) => {
        worker.onmessage = ({ data }) => {
          if (data?.progreso) return;
          if (data?.etapa) {
            const { stage, status, vigila, ...extra } = data.etapa;
            if (status === 'bytes') tracker.bytes(stage, extra.bytes, extra.total ?? null);
            else tracker.set(stage, status, extra);
            if (vigila) tracker.watch(stage);
            return;
          }
          if (data?.ok) res(data); else rej(new Error(data?.error ?? 'prefetch failed'));
        };
        worker.onerror = (ev) => rej(new Error('the inference worker failed: ' + (ev?.message ?? 'no message')));
        worker.postMessage({ id: 1, cmd: 'prefetch', transformersUrl: _urlAbsoluta(urlLib), model,
          modelHost: _urlAbsoluta(opc.modelHost ?? null), files, wasmPaths,
          integrity: MODEL_INTEGRITY,
          expectedBytes: escalon ? Math.round((escalon.weightsMb + escalon.runtimeMb) * 1e6) : undefined });
      });
    })();
    let r;
    try {
      r = await withLoadLimits(trabajo, { signal: limits.signal, timeoutMs: limits.timeoutMs,
        onAbandon: (code) => { espera.abort(); termina(); fallaAbiertas(tracker, PRE, code === 'load-timeout' ? 'timeout' : 'aborted'); } });
    } catch (e) {
      fallaAbiertas(tracker, PRE, 'error');
      return 'failed';
    } finally {
      termina();
    }
    if (r.prefetched) return faltaRuntime ? 'failed' : 'done';
    if (r.reason === 'network' || r.reason === 'error') return 'failed';
    for (const st of PRE) {
      const e = tracker.snapshot()[st];
      if (!e || (e.status !== 'done' && e.status !== 'failed')) tracker.skip(st, r.reason === 'no-quota' ? 'no-quota' : 'unsupported');
    }
    return faltaRuntime ? 'failed' : 'skipped';
  } finally {
    tracker.dispose();
  }
}

async function precargaCara(config, limits, emit) {
  const tracker = makeStageTracker({ emit, stallMs: limits.stallMs });
  const PADRE = { parent:   ('face-model') };
  const corte = new AbortController();
  const lee = async (u) => {
    const r = await fetch(u, { signal: corte.signal });
    if (!r.ok) throw new Error('HTTP ' + r.status + ' for ' + u);
    await r.arrayBuffer();
  };
  const trabajo = (async () => {
    tracker.set('face-model', 'running');
    tracker.set('vision-runtime', 'running', PADRE);
    tracker.set('face-asset', 'running', PADRE);
    const pRuntime = (async () => {
      const { FilesetResolver } = await import(/* @vite-ignore */ /* webpackIgnore: true */ config.visionUrl);
      const res = await FilesetResolver.forVisionTasks(config.wasmUrl);
      await Promise.all([res?.wasmLoaderPath, res?.wasmBinaryPath].filter(Boolean).map(lee));
      tracker.done('vision-runtime', PADRE);
    })();
    const pAsset = Promise.all([config.faceModelUrl, config.models.hands ? config.handModelUrl : null,
                                config.models.body ? config.poseModelUrl : null].filter(Boolean).map(lee))
      .then(() => tracker.done('face-asset', PADRE));
    await Promise.all([pRuntime, pAsset]);
    tracker.skip('vision-create', 'not-requested', PADRE);
    tracker.done('face-model');
  })();
  try {
    await withLoadLimits(trabajo, { signal: limits.signal, timeoutMs: limits.timeoutMs,
      onAbandon: (code) => {
        corte.abort();
        fallaAbiertas(tracker, ['vision-runtime', 'face-asset', 'face-model'], code === 'load-timeout' ? 'timeout' : 'aborted');
      } });
    return 'done';
  } catch (e) {
    const reason = e instanceof TypeError ? 'network' : 'error';
    fallaAbiertas(tracker, ['vision-runtime', 'face-asset', 'face-model'], reason);
    return 'failed';
  } finally {
    tracker.dispose();
  }
}


function opcionesDeCargaDeVoz(o) {
  return { model: o.model ?? null, dtype: o.dtype ?? null, device: o.device ?? null,
           wasmPaths: o.wasmPaths ?? null, transformersUrl: o.transformersUrl ?? null,
           transformers: o.transformers ?? null, modelHost: o.modelHost ?? null,
           sileroVad: o.sileroVad ?? false, proxy: o.proxy ?? false, allowWasmWorker: !!o.allowWasmWorker };
}

function opcionesDeEjecucionDeVoz(o) {
  return { language: o.language, vad: o.vad ?? {},
           minAvgLogprob: o.minAvgLogprob === undefined ? -1.0 : o.minAvgLogprob,
           repetitionLoop: o.repetitionLoop === undefined ? true : o.repetitionLoop,
           diarization: o.diarization ?? false };
}

function camposDistintos(a, b) {
  return Object.keys(a).filter((c) => (c === 'transformers' ? a[c] !== b[c]
    : JSON.stringify(a[c]) !== JSON.stringify(b[c])));
}
const PREPARADO_INTERNO = Symbol('KodecPrepared');

function razonDeFallo(e) {
  return e?.code === 'load-timeout' ? 'timeout' : e?.code === 'load-aborted' ? 'aborted' : 'load-failed';
}
function razonDeEtapas(etapas) {
  const r = Object.values(etapas).find((d) => d?.status === 'failed')?.reason;
  return r === 'timeout' || r === 'aborted' ? r : 'load-failed';
}

function estadoDeParte(p) {
  if (!p?.pedida) return { state: 'none', reason: 'not-requested', origin: null };
  const state = p.estado === 'done' ? 'ready' : p.estado === 'moved' ? 'adopted' : p.estado;
  const sinMotivo = state === 'ready' || state === 'loading' || state === 'adopted' || state === 'cached';
  return { state, reason: sinMotivo ? null : (p.reason ?? null),
           origin: state === 'none' ? null : (p.origen ?? 'prepare') };
}

function asientaAsa(h, cargas) {
  h.ready = Promise.all(cargas).then(() => {
    const real = (p) => (p.estado === 'moved' ? p.destino : p);
    const ok = (p) => ['done', 'cached', 'adopted'].includes(real(p).estado);
    const pedidas = [h._cara, h._voz].filter((p) => p.pedida);
    const listas = pedidas.filter(ok).length;
    h.outcome = listas === pedidas.length ? 'ready' : listas === 0 ? 'failed' : 'partial';
    h._listo = true;
    const etapas = { ...h._etapas };
    if (h._cara.estado === 'moved') Object.assign(etapas, h._cara.destino.casa._etapasDe('cara'));
    if (h._voz.estado === 'moved') Object.assign(etapas, h._voz.destino.casa._etapasDe('voz'));
    h.stages = etapas;
  });
}

function cedeVoz(v, t, topeMs) {
  v.estado = 'loading';
  v.t = t;
  v.corte = new AbortController();
  t._cede();
  let reloj;
  const quieto = Promise.resolve(t._chain).catch(() => {}).then(() => 'quieto');
  const tope = new Promise((r) => { reloj = setTimeout(() => r('tope'), topeMs); });
  const corte = new Promise((r) => v.corte.signal.addEventListener('abort', () => r('corte'), { once: true }));
  v.promesa = Promise.race([quieto, tope, corte]).then((que) => {
    clearTimeout(reloj);
    if (v.estado !== 'loading' || v.t !== t) return;
    v.t = null;
    if (que === 'tope') {
      v.estado = 'failed';
      v.reason = 'settle-timeout';
      if (t._worker) { try { t.dispose(); } catch {   } }
      else quieto.then(() => { try { t.dispose(); } catch {   } });
      return;
    }
    const nuevo = t._trasplanta(v.cfg ?? {});
    try { t.dispose(); } catch {   }
    if (!nuevo) { v.estado = 'failed'; v.reason = 'engine-died'; return; }
    v.valor = nuevo;
    v.estado = 'done';
    nuevo._onMuerte = () => {
      if (v.estado !== 'done' || v.valor !== nuevo) return;
      v.estado = 'failed';
      v.reason = 'engine-died';
      v.valor = null;
      try { nuevo.dispose(); } catch {   }
    };
  });
  return v.promesa;
}

function absorbeParte(h0, h1, nombre) {
  const p = h0[nombre];
  Object.assign(h1._etapas, h0._etapasDe(nombre === '_cara' ? 'cara' : 'voz'));
  if (nombre === '_voz') {
    if (h0.transcription) h1.transcription = h0.transcription;
    Object.defineProperty(h0, 'transcription', { configurable: true, enumerable: true,
      get: () => h1.transcription });
  }
  if (p.oyente === undefined) p.oyente = h0._onStage;
  h0[nombre] = { pedida: true, estado: 'moved', destino: p, origen: p.origen, reason: null, valor: null };
  h1[nombre] = p;
  p.casa = h1;
  return p.promesa ?? Promise.resolve();
}
const ETAPAS_CARA = ['face-model', 'vision-runtime', 'face-asset', 'vision-create'];

export class KodecPrepared {
  constructor(clave) {
    if (clave !== PREPARADO_INTERNO) throw new TypeError('KodecPrepared is created by Kodec.prepare()');
    this.outcome = null;
    this.stages = {};
    this.transcription = null;
    this.ready = Promise.resolve();
    this._etapas = {};
    this._onStage = null;
    this._listo = false;
    this._dueno = null;
    this._liberado = false;
    this._cara = { pedida: false, estado: 'none', valor: null, promesa: null, corte: null, cfg: null, razon: null, motivo: null,
                   origen: null, reason: null, casa: this, oyente: undefined };
    this._voz = { pedida: false, estado: 'none', valor: null, promesa: null, corte: null, cfg: null, razon: null, motivo: null, t: null,
                  origen: null, reason: null, casa: this, oyente: undefined };
  }

  get parts() { return { face: estadoDeParte(this._cara), speech: estadoDeParte(this._voz) }; }

  _anota(d) {
    let det = d;
    if (d?.status === 'failed') {
      const p = ETAPAS_CARA.includes(d.stage) ? this._cara : this._voz;
      det = p.motivo ? { ...d, cutBy: 'adopter', adopterReason: p.motivo } : { ...d, cutBy: 'prepare' };
      if (p.razon) det.reason = p.razon;
    }
    this._etapas[det.stage] = det;
    if (this._listo) this.stages = { ...this._etapas };
    const p = ETAPAS_CARA.includes(det.stage) ? this._cara : this._voz;
    const oyente = p.oyente !== undefined ? p.oyente : this._onStage;
    try { oyente?.(det); } catch {   }
  }

  release() {
    if (this._liberado) return;
    this._liberado = true;
    this._liberaCara(null, null, 'released');
    this._liberaVoz(null, null, 'released');
  }

  _liberaCara(razon = null, motivo = null, publico = null) {
    const c = this._cara;
    if (c.estado === 'loading' || c.estado === 'done') c.reason = publico ?? motivo ?? razon ?? 'released';
    if (c.estado === 'loading') {
      if (!this._yaFallo(ETAPAS_CARA)) { c.razon = razon; c.motivo = motivo; }
      c.estado = 'released';
      c.corte?.abort();
    }
    else if (c.estado === 'done') { cierraLandmarkers(c.valor); c.valor = null; c.estado = 'released'; }
  }

  _liberaVoz(razon = null, motivo = null, publico = null) {
    const v = this._voz;
    if (v.estado === 'loading' || v.estado === 'done') v.reason = publico ?? motivo ?? razon ?? 'released';
    if (v.estado === 'loading') {
      if (!this._yaFallo(ETAPAS_VOZ)) { v.razon = razon; v.motivo = motivo; }
      v.estado = 'released';
      v.corte?.abort();
      try { v.t?.dispose(); } catch {   }
    } else if (v.estado === 'done') {
      try { v.valor?.dispose(); } catch {   }
      v.valor = null;
      v.estado = 'released';
    }
  }

  _yaFallo(etapas) { return etapas.some((st) => this._etapas[st]?.status === 'failed'); }

  _cierraAbiertas(etapas) {
    const abiertas = etapas.filter((st) => ['pending', 'running', 'stalled'].includes(this._etapas[st]?.status));
    if (!abiertas.length) return;
    const previa = etapas.map((st) => this._etapas[st]).find((d) => d?.status === 'failed');
    const reason = previa?.reason ?? 'aborted';
    for (const st of abiertas) {
      const e = this._etapas[st];
      this._anota({ stage: e.stage, ...(e.parent ? { parent: e.parent } : {}), status: 'failed', reason,
                    ms: e.ms, bytes: e.bytes, total: e.total, source: e.source });
    }
  }

  _liberaRestante(motivo = null) { this._liberaCara(null, motivo); this._liberaVoz(null, motivo); }

  _etapasDe(parte) {
    const de = parte === 'cara' ? ETAPAS_CARA : ETAPAS_VOZ;
    return Object.fromEntries(Object.entries(this._etapas).filter(([st]) => de.includes(st)));
  }

  async _toma(parte, limits) {
    const p = parte === 'cara' ? this._cara : this._voz;
    if (!p.pedida || (p.estado !== 'loading' && p.estado !== 'done')) return null;
    if (p.estado === 'loading') {
      const l = normalizeLoadLimits({ signal: limits?.signal ?? null, timeoutMs: limits?.timeoutMs ?? null });
      try {
        await withLoadLimits(p.promesa, { signal: l.signal, timeoutMs: l.timeoutMs,
          onAbandon: (code) => {
            if (limits?.vigente && !limits.vigente()) return;
            const razon = code === 'load-timeout' ? 'timeout' : 'aborted';
            const motivo = limits?.motivo?.(code) ?? razon;
            if (parte === 'cara') this._liberaCara(razon, motivo); else this._liberaVoz(razon, motivo);
          } });
      } catch (e) {
        if (e && typeof e === 'object' && !e.stage) e.stage = parte === 'cara' ? 'face-model' : 'stt-library';
        throw e;
      }
    }
    if (limits?.vigente && !limits.vigente()) return null;
    if (p.estado !== 'done') return null;
    p.estado = 'adopted';
    const v = p.valor;
    p.valor = null;
    return v;
  }
}

const SUBETAPAS_CARA =   (['vision-runtime', 'face-asset', 'vision-create']);

async function cargaLandmarkers(config, limits, tracker) {
  const corte = new AbortController();
  let abandonada = false;
  let abandonoEn = null;
  const abiertas = new Set();
  const PADRE = { parent:   ('face-model') };
  const abre = (stage) => { abiertas.add(stage); tracker.set(stage, 'running', PADRE); };
  const cierra = (stage, extra) => { abiertas.delete(stage); if (!abandonada) tracker.done(stage, { ...PADRE, ...extra }); };
  const falla = (stage, reason) => {
    if (abandonada) return;
    for (const st of [stage, ...abiertas]) { abiertas.delete(st); tracker.fail(st, reason, PADRE); }
    tracker.fail('face-model', reason);
  };

  const interna = (async () => {
    tracker.set('face-model', 'running');
    abre('vision-runtime');
    abre('face-asset');
    tracker.watch('face-asset');
    const pRuntime = import(/* @vite-ignore */ /* webpackIgnore: true */ config.visionUrl).then(
      (m) => { cierra('vision-runtime'); return m; },
      (e) => { falla('vision-runtime', 'error'); throw e; });
    const urls = [config.faceModelUrl,
                  config.models.hands ? config.handModelUrl : null,
                  config.models.body ? config.poseModelUrl : null];
    const leidos = urls.map(() => 0);
    const totales = urls.map((u) => (u ? null : 0));
    const pAsset = Promise.all(urls.map((u, i) => (!u ? null : downloadModelAsset(u, {
      integrity: integrityFor(u),
      signal: corte.signal,
      alBytes: (n, total) => {
        leidos[i] = n;
        totales[i] = total;
        if (abandonada) return;
        const suma = totales.every((t) => t !== null) ? totales.reduce((a, b) => a + b, 0) : null;
        tracker.bytes('face-asset', leidos.reduce((a, b) => a + b, 0), suma);
      },
    })))).then((bufs) => {
      const fuentes = urls.filter(Boolean).map(origenDeDescarga);
      const source = fuentes.includes('network') ? 'network'
                   : fuentes.every((x) => x === 'cache') ? 'cache' : 'unknown';
      cierra('face-asset', { source });
      return bufs;
    }, (e) => {
      falla('face-asset', e?.reason === 'integrity' ? 'integrity'
        : e?.name === 'TypeError' || e instanceof TypeError ? 'network' : 'error');
      throw e;
    });
    const [{ FaceLandmarker, HandLandmarker, PoseLandmarker, FilesetResolver }, [caraBuf, manoBuf, cuerpoBuf]] =
      await Promise.all([pRuntime, pAsset]);
    if (abandonada) return null;

    abre('vision-create');
    try {
      const resolver = await FilesetResolver.forVisionTasks(config.wasmUrl);
      const build = async (delegate) => {
        const vigia = delegate === 'GPU' ? lienzoVigilado() : null;
        const r = await Promise.all([
        FaceLandmarker.createFromOptions(resolver, {
          baseOptions: { modelAssetBuffer: caraBuf, delegate },
          ...(vigia ? { canvas: vigia.lienzo } : {}),
          outputFaceBlendshapes:              true,
          outputFacialTransformationMatrixes: true,
          runningMode: 'VIDEO',
          numFaces:    1,
          minFaceDetectionConfidence: 0.3,
          minFacePresenceConfidence:  0.3,
          minTrackingConfidence:      0.3,
        }),
        !manoBuf ? null : HandLandmarker.createFromOptions(resolver, {
          baseOptions: { modelAssetBuffer: manoBuf, delegate },
          runningMode: 'VIDEO',
          numHands:    2,
        }),
        !cuerpoBuf ? null : PoseLandmarker.createFromOptions(resolver, {
          baseOptions: { modelAssetBuffer: cuerpoBuf, delegate },
          runningMode: 'VIDEO',
          numPoses:    1,
        }),
        ]);
        if (vigia) { vigia.cara = r[0]; if (vigia.perdido) CARAS_SIN_CONTEXTO.add(r[0]); }
        return r;
      };
      const wanted = config.delegate === 'auto' ? 'GPU' : config.delegate;
      let creados, delegateUsed = wanted, cayoDeGpu = false;
      try {
        creados = await build(wanted);
      } catch (err) {
        if (config.delegate !== 'auto' || abandonada) throw err;
        config.onGpuFallback?.(err);
        creados = await build('CPU');
        delegateUsed = 'CPU';
        cayoDeGpu = true;
      }
      const [face, hand, pose] = creados;
      cierra('vision-create');
      if (!abandonada) tracker.done('face-model');
      return { face, hand, pose, delegateUsed, cayoDeGpu };
    } catch (e) {
      falla('vision-create', 'error');
      throw e;
    }
  })();

  interna.then((r) => { if (abandonada) cierraLandmarkers(r); }, () => {});

  const { signal, timeoutMs } = limits;
  try {
    return   (await withLoadLimits(interna, { signal, timeoutMs, onAbandon: (code) => {
      const subStage = SUBETAPAS_CARA.find((st) => abiertas.has(st)) ?? 'vision-create';
      falla(subStage, code === 'load-timeout' ? 'timeout' : 'aborted');
      abandonada = true;
      corte.abort();
      abandonoEn = subStage;
    } }));
  } catch (e) {
    if (e?.code === 'load-timeout' || e?.code === 'load-aborted') {
      e.stage = 'face-model';
      e.subStage = abandonoEn;
    }
    throw e;
  }
}

export function makeModelProgress(emit, { minGapMs = 100, onSyntheticTotal = null } = {}) {
  const porFichero = new Map();
  const ahora = () => (globalThis.performance ?? Date).now();
  const estado = (f) => {
    let st = porFichero.get(f);
    if (!st) {
      st = { totalKnown: true, ultimoTotal: null, maxCargado: 0,
             ultimoEnvio: -Infinity, retenido: null, vistoProgreso: false };
      porFichero.set(f, st);
    }
    return st;
  };
  const compone = (st, raw) => ({
    model:  typeof raw.name === 'string' ? raw.name : null,
    file:   typeof raw.file === 'string' ? raw.file : null,
    status: typeof raw.status === 'string' ? raw.status : null,
    loaded: Number.isFinite(raw.loaded) ? raw.loaded : null,
    total:    st.totalKnown && Number.isFinite(raw.total)    ? raw.total    : null,
    progress: st.totalKnown && Number.isFinite(raw.progress) ? raw.progress : null,
    totalKnown: st.totalKnown,
  });
  const sale = (st, d) => { st.ultimoEnvio = ahora(); emit(d); };
  return {
    onEvent(raw) {
      if (!raw || typeof raw !== 'object') return;
      const clave = typeof raw.file === 'string' ? raw.file : '(no file)';
      const st = estado(clave);
      if (raw.status !== 'progress') {
        if (st.retenido) { const r = st.retenido; st.retenido = null; sale(st, compone(st, r)); }
        sale(st, compone(st, raw));
        return;
      }
      const total   = Number.isFinite(raw.total)  ? raw.total  : null;
      const cargado = Number.isFinite(raw.loaded) ? raw.loaded : null;
      if (st.ultimoTotal !== null && total !== null && total > st.ultimoTotal && st.totalKnown) {
        st.totalKnown = false;
        if (onSyntheticTotal) onSyntheticTotal(clave);
      }
      if (total   !== null) st.ultimoTotal = total;
      if (cargado !== null) st.maxCargado = Math.max(st.maxCargado, cargado);
      let forzar = false;
      if (st.retenido) {
        st.retenido = null;
        forzar = true;
      } else if (!st.vistoProgreso && total !== null && cargado !== null && cargado >= total) {
        st.vistoProgreso = true;
        st.retenido = raw;
        return;
      }
      st.vistoProgreso = true;
      const ultimo = st.totalKnown && total !== null && cargado !== null && cargado >= total;
      if (forzar || ultimo || ahora() - st.ultimoEnvio >= minGapMs) sale(st, compone(st, raw));
    },
    get summary() {
      let bytes = 0, todosConocidos = true;
      for (const st of porFichero.values()) {
        bytes += st.maxCargado;
        if (!st.totalKnown) todosConocidos = false;
      }
      return { files: porFichero.size,
               bytesLoaded: porFichero.size ? bytes : null,
               totalKnown: porFichero.size ? todosConocidos : null };
    },
  };
}

export class KodecTranscriber {
  static _TRASPLANTE = Object.freeze({
    mueve: ['_worker', '_asr', '_silero', '_msgSeq'],
    copia: ['model', 'modelReason', 'dtype', 'device', 'deviceFellBackFrom', 'artifact', 'modelLoad',
            '_sileroListoWorker', '_sileroOpts', 'workerFailedBecause', 'workerBlockedByCsp', '_fasesWorker',
            '_predescarga', '_gcIdioma', '_monolingual', 'language', 'languageSource', '_idiomaPedido',
            '_wasmPathsEfectivas', '_escalonMemoria', '_reintentoPorAligerar'],
    comprueba: ['_llamadasEnVuelo', '_runsVivos', '_intentoAbierto', '_workerMurio'],
    constructor: ['_deviceOverride', '_dtypeOverride', '_loadOpts', '_modelExplicito', '_modelHost',
                  '_modelosMediaPipe', '_proxy', '_soloEnWorker', '_wasmPaths', '_topeReintentoMs'],
    limpio: ['_avisoConfianzaDado', '_avisoSinReloj', '_avisoTotalSintetico', '_cediendo', '_cerrado', '_chain',
             '_diarizer', '_esperaTurno', '_esperandoTurno', '_etapaAbandonada', '_etapas', '_idIntento', '_idsCortables',
             '_limites',
             '_minAvgLogprob', '_onCost', '_onDiscarded', '_onDiscardedVad', '_onError', '_onLatencia', '_onNoClock',
             '_onProgreso', '_onStage', '_onTranscript', '_paused', '_pending', '_progreso', '_repeticion',
             '_sampleBase', '_sampleToEpochMs', '_sesion', '_srcRate', '_uttSeq', '_vad', '_vadNoiseFloorUltimo',
             '_vadOpts', '_vadStatsAcum', '_vadThresholdUltimo', 'lastAvgLogprob', 'lastCost', 'lastSilero',
             'lastTokens', 'pending', 'stats', '_ultimaFallo', '_onMuerte'],
  });

  constructor({ model, dtype = null, language,
                onTranscript = null, vad = {}, diarization = false,
                transformers = null, transformersUrl = null,
                modelHost = null, wasmPaths = null, device = null, proxy = false, allowWasmWorker = false,
                onStage = null, limits = null,
                minAvgLogprob = -1.0,
                repetitionLoop = true,
                sileroVad = false,
                modelosMediaPipe = null,
                onProgress = null } = {}) {
    this._proxy = proxy;
    this._soloEnWorker = !!allowWasmWorker;
    this._modelosMediaPipe = modelosMediaPipe;
    this._reintentoPorAligerar = false;
    this._deviceOverride = device;
    this._loadOpts  = { transformers, transformersUrl };
    this._modelHost = modelHost;
    this._wasmPaths = wasmPaths;
    this._wasmPathsEfectivas = wasmPaths;
    this._modelExplicito = typeof model === 'string' && model.length > 0;
    this.model = this._modelExplicito ? model : null;
    this._dtypeOverride = dtype;
    this.modelReason = null;
    this.deviceFellBackFrom = null;
    this._idiomaPedido = language;
    this.language = language ?? null;
    this.languageSource = null;

    this.device = null;
    this.dtype = null;
    this._asr = null;
    this._runsVivos = new Set();
    this._worker = null;
    this._workerMurio = false;
    this.workerFailedBecause = null;
    this.artifact = null;
    this._onTranscript = onTranscript;
    this._vadOpts = vad;
    this._vad = null;
    this._srcRate = null;
    this._diarizer = diarization ? new OnlineDiarizer(diarization === true ? {} : diarization) : null;
    this._paused     = false;
    this._pending    = [];
    this._sesion     = [];
    this._sampleBase = 0;
    this._sampleToEpochMs = null;
    this._avisoSinReloj = false;
    this._avisoConfianzaDado = false;
    this.stats = { discardedAnnotationOnly: 0, discardedEmpty: 0, discardedLowConfidence: 0,
                   discardedBySilero: 0, emitted: 0,
                   discardedRepetitionLoop: 0,
                   retriedSplit: 0,
                   recoveredMs: 0,
                   lostOnClose: 0,
                   inferenceErrors: 0,
                   confidenceMeasured: 0, confidenceUnmeasurable: 0 };
    this.pending = 0;
    this._uttSeq = 0;
    this._onError    = null;
    this._onLatencia = null;
    this.workerBlockedByCsp = false;
    this._onDiscarded = null;
    this._onDiscardedVad = null;
    this._minAvgLogprob = minAvgLogprob;
    this._topeReintentoMs = TOLERABLE_LATENCY_MS / 2;
    this._repeticion = (repetitionLoop === false || repetitionLoop === null) ? null
      : (repetitionLoop === true ? {} : { ...repetitionLoop });
    this._sileroOpts = sileroVad;
    this._vadStatsAcum = {};
    this._vadThresholdUltimo = null;
    this._vadNoiseFloorUltimo = null;
    this._silero = null;
    this._sileroListoWorker = null;
    this._llamadasEnVuelo = null;
    this._onCost = null;
    this._onNoClock = null;
    this.lastSilero = null;
    this.lastAvgLogprob = null;
    this.lastTokens = 0;
    this.modelLoad = null;
    this._progreso = onProgress
      ? makeModelProgress((d) => { try { onProgress(d); } catch (e) {   } },
                          { onSyntheticTotal: (f) => this.#avisaTotalSintetico(f) })
      : null;
    this._onProgreso = this._progreso ? ((pr) => {
      this._progreso.onEvent(pr);
      const b = this._progreso.summary.bytesLoaded;
      if (b !== null && this._predescarga?.prefetched !== true) this._etapas?.bytes('stt-weights', b);
    }) : null;
    this._onStage = onStage;
    this._limites = normalizeLoadLimits(limits);
    this._etapas = null;
    this._etapaAbandonada = null;
    this._avisoTotalSintetico = false;
    this._cerrado = false;
    this._cediendo = false;
    this._idsCortables = new Set();
    this._ultimaFallo = false;
    this._onMuerte = null;
    this._intentoAbierto = false;
    this._predescarga = null;
    this._idIntento = null;
    this._esperaTurno = null;
    this._esperandoTurno = false;
  }

  _cede() {
    this._cediendo = true;
    this._paused = true;
    this._pending = [];
    this._onTranscript = null; this._onError = null; this._onLatencia = null; this._onCost = null;
    this._onDiscarded = null; this._onDiscardedVad = null; this._onNoClock = null;
    this._progreso = null; this._onStage = null; this._onProgreso = null;
    this._sampleToEpochMs = null;
    this._liquidaCola();
    this._diarizer = null;
    if (this._worker && this._idsCortables.size) {
      try { this._worker.postMessage({ cmd: 'cut', ids: [...this._idsCortables] }); } catch {   }
    }
  }

  _trasplanta(cfg) {
    if (this._llamadasEnVuelo?.size || this._runsVivos?.size || this._motorMuerto() || (!this._worker && !this._asr)) return null;
    if (this._intentoAbierto) { markSurvived(this._idIntento); this._intentoAbierto = false; }
    const n = new KodecTranscriber({ ...cfg, modelosMediaPipe: this._modelosMediaPipe });
    const T = KodecTranscriber._TRASPLANTE;
    for (const p of [...T.copia, ...T.mueve]) if (Object.prototype.hasOwnProperty.call(this, p)) n[p] = this[p];
    this._worker = null;
    this._asr = null;
    this._silero = null;
    const w = n._worker;
    if (w) { w.onmessage = null; w.onerror = null; n._instalaManejadoresWorker(w); }
    return n;
  }

  _motorMuerto() { return this._workerMurio && !this._asr; }

  _cortado() { return this._cerrado || this._cediendo; }

  _cortaSiCerrado() {
    if (!this._cortado()) return;
    const err = new Error('KodecTranscriber closed');
    err.porCierre = true;
    throw err;
  }

  _liquidaCola() {
    this.stats.lostOnClose += this.pending;
    this.pending = 0;
    if (this._vad) this._acumulaVadStats();
    this._vad = null;
  }

  _cuentaRun(p) {
    const vivos = this._runsVivos;
    vivos.add(p);
    const quita = () => { vivos.delete(p); };
    Promise.resolve(p).then(quita, quita);
    return p;
  }

  static _sueltaSesiones(asr, silero, tras) {
    if (!asr && !silero) return;
    const suelta = () => {
      try { Promise.resolve(asr?.dispose?.()).catch(() => {}); } catch {   }
      try { Promise.resolve(silero?.release?.()).catch(() => {}); } catch {   }
    };
    if (tras) Promise.resolve(tras).catch(() => {}).then(suelta);
    else suelta();
  }

  _abortaSiCerrado() {
    if (!this._cerrado) return;
    if (this._intentoAbierto) { markSurvived(this._idIntento); this._intentoAbierto = false; }
    KodecTranscriber._sueltaSesiones(this._asr, this._silero);
    this._asr = null;
    this._silero = null;
    const err = new Error('KodecTranscriber disposed while loading');
    err.porCierre = true;
    throw err;
  }

  #avisaTotalSintetico(fichero) {
    if (this._avisoTotalSintetico) return;
    this._avisoTotalSintetico = true;
    console.warn('[kodec] the weights are being served WITHOUT `Content-Length` (first seen on "'
      + fichero + '"). Two consequences, and the second is the expensive one: the progress '
      + 'percentage cannot be computed, so `total` and `progress` arrive as `null` with '
      + '`totalKnown: false`; and transformers.js grows its buffer by reallocating and copying it '
      + 'on EVERY network chunk, which for 145 MB is thousands of copies of an ever-growing buffer '
      + 'on a device where the tab already dies from memory. Serve the .onnx files with a '
      + '`Content-Length` header (no chunked or compressed transfer encoding), or turn '
      + '`progress` off: without it the library reads the body in one go and never takes that path.');
  }

  _avisaDtypePesado() {
    if (this._modelExplicito && this.device === 'wasm' && /^(fp32|fp16)$/.test(this.dtype)) {
      console.warn(`[kodec] ${this.model} with dtype='${this.dtype}' in WASM is 4x the weights of a `
        + 'quantised export, and on iOS without WebGPU that reloads the tab. '
        + 'Pass the dtype your model exports, or pass nothing and let '
        + 'Kodec choose.');
    }
  }

  async init() {
    const t0Carga = (globalThis.performance ?? Date).now();
    const l = this._limites;
    this._etapas?.dispose();
    const etapas = makeStageTracker({ emit: (d) => { try { this._onStage?.(d); } catch {   } },
                                      stallMs: l.stallMs });
    this._etapas = etapas;
    this._etapaAbandonada = null;
    try {
      return await withLoadLimits(this._initEntero(t0Carga), { signal: l.signal, timeoutMs: l.timeoutMs,
        onAbandon: (code) => {
          this._etapaAbandonada = this._fallaEtapasAbiertas(code === 'load-timeout' ? 'timeout' : 'aborted');
          this.dispose();
        } });
    } catch (e) {
      if (e?.code === 'load-timeout' || e?.code === 'load-aborted') e.stage = this._etapaAbandonada;
      else if (!e?.porCierre) this._fallaEtapasAbiertas(e?.code === 'stt-runtime-missing' ? 'network' : 'error');
      throw e;
    } finally {
      etapas.dispose();
    }
  }

  _fallaEtapasAbiertas(reason) {
    const foto = this._etapas?.snapshot() ?? {};
    const abiertas = ETAPAS_VOZ.filter((st) => ['pending', 'running', 'stalled'].includes(foto[st]?.status));
    const primera = abiertas[0] ?? ETAPAS_VOZ.find((st) => !foto[st]) ?? 'stt-session';
    for (const st of abiertas.length ? abiertas : [primera]) this._etapas?.fail(st, reason);
    return primera;
  }

  _saltaEtapas(blocker) {
    for (const st of ETAPAS_VOZ) this._etapas?.skip(st, blocker);
  }

  async _initEntero(t0Carga) {
    this._esperaTurno = new AbortController();
    if (this._cerrado) this._esperaTurno.abort();
    this._esperandoTurno = false;
    let suelta;
    try {
      suelta = await turnoDeCargaDeVoz({ signal: this._esperaTurno.signal,
                                         onPending: () => {
                                           this._esperandoTurno = true;
                                           this._etapas?.set('stt-library', 'pending', { pending: 'another-load' });
                                         } });
    } finally {
      this._esperandoTurno = false;
    }
    try {
      return await this._initConTurno(t0Carga);
    } finally {
      if (this._intentoAbierto) { markSurvived(this._idIntento); this._intentoAbierto = false; }
      suelta();
    }
  }

  static _reiniciaColaParaPruebas() {
    _generacionColaVoz++;
    _turnoVozOcupado = false;
    _esperanTurnoVoz = [];
  }

  async _initConTurno(t0Carga) {
    this._workerMurio = false;
    this.workerFailedBecause = null;
    this.artifact = null;
    const seguro = safeConfiguration({ models: this._modelosMediaPipe });
    if (seguro.exhausted && !this._modelExplicito) {
      throw new Error('KodecTranscriber: on this device every verified speech configuration has '
        + 'killed the tab while loading, so it is not attempted again. Video capture is '
        + 'unaffected. Call forgetMemoryLimit() to retry, or pass an explicit `model` if you '
        + 'know what you are doing.');
    }
    this.device = this._deviceOverride ?? await pickDevice();
    this._abortaSiCerrado();
    if (degradaPorFaltaDeJspi(this.device, this._wasmPaths)) {
      console.warn('[kodec] this browser has no JSPI, so there is no safe WebGPU artefact for '
        + 'transcription (see runtimeForDevice()); wasm is used directly, without trying WebGPU '
        + 'first.');
      this.deviceFellBackFrom = 'webgpu';
      this.device = 'wasm';
    }
    const motor = wasmPathsParaEsteMotor(this._wasmPaths, this.device);
    this._wasmPathsEfectivas = motor.rutas;
    if (motor.convertidas) {
      this._etapas?.set('stt-runtime', 'running');
      const falta = await ficheroDeRuntimeQueFalta(  (motor.rutas));
      this._abortaSiCerrado();
      if (falta) throw errorDeRuntimeQueFalta(  (this._wasmPaths), motor.variante, falta);
    } else if (esWebKit() === true && motor.rutas && typeof motor.rutas === 'object'
               && Object.values(motor.rutas).some((v) => typeof v === 'string' && /\.(asyncify|jsep)\./.test(v))) {
      console.warn('[kodec] wasmPaths points at the Asyncify build of onnxruntime (.asyncify.) on WebKit. That build '
        + 'is the one implicated in WebKit\'s WASM compilation-thread memory growth; the build that '
        + 'works there is the plain one, ort-wasm-simd-threaded.{mjs,wasm}. It is used as given.');
    }
    if (needsExplicitDtype(this.device, this._modelExplicito ? this.model : null, this._dtypeOverride)) {
      console.warn('[kodec] ' + DTYPE_REQUIRED_MESSAGE);
      this._saltaEtapas('dtype-required');
      return false;
    }
    const auto = pickSpeechModel(this.device, { models: this._modelosMediaPipe });
    this._escalonMemoria = auto.rung ?? 0;
    this._reintentoPorAligerar = auto.retryBecauseLighter === true;
    if (auto.retryBecauseLighter) {
      console.warn('[kodec] the load that killed the tab on this device ran with more MediaPipe '
        + 'models loaded than are loaded now, so the memory peak is not the same: the best '
        + 'configuration is retried once. If it dies again, it will not be retried.');
    }
    if (auto.degradedByDeath && auto.model) {
      console.warn('[kodec] an earlier load of the speech model killed the tab on this device, '
        + `so it steps down to ${auto.model.split('/').pop()}/${auto.dtype}. Transcription will `
        + 'be worse. Call `forgetMemoryLimit()` to retry the good one.');
    }
    if (!this._modelExplicito) this.model = auto.model;
    this.dtype = this._dtypeOverride || (this._modelExplicito ? (this.device === 'webgpu' ? 'q4' : 'fp32')
                                                             : auto.dtype);
    this.modelReason = this._modelExplicito ? 'explicit' : auto.why;
    if (/^(q8|int8|uint8|quantized)$/.test(this.dtype)) {
      console.warn(`[kodec] dtype='${this.dtype}' fails to create the session with the onnxruntime `
        + 'that transformers.js 4.2.0 ships: "TransposeDQWeightsForMatMulNBits Missing required '
        + 'scale". It is a known regression (onnxruntime#28306) over these exports, not a problem in '
        + 'your code. Use q4, which does work on both backends.');
    }
    this._avisaDtypePesado();
    const marca = (desde) => {
      if (this._modelExplicito || this._intentoAbierto) return;
      this._idIntento = markAttempt(this._escalonMemoria ?? 0, { models: this._modelosMediaPipe,
                                                reintento: this._reintentoPorAligerar,
                                                artifact: expectedArtifact(this.device, this._wasmPathsEfectivas),
                                                executor: this.device, desde });
      this._intentoAbierto = true;
    };
    const rutasWorker = _urlAbsoluta(this._wasmPathsEfectivas || runtimeForDevice(this.device) || null);
    const ficherosEscalon = LADDER_FILES[this.model + '|' + this.dtype] ?? null;
    const escalon = ESCALERA.find((r) => r.model === this.model && r.dtype === this.dtype) ?? null;
    const preDescarga = prefetchRetenidoPor() === null && !this._loadOpts.transformers && !!ficherosEscalon
      && !!rutasWorker && typeof rutasWorker === 'object' && !!rutasWorker.wasm && !!rutasWorker.mjs
      && typeof globalThis.caches !== 'undefined';
    if (!preDescarga) marca();

    let Tensor = null;

    const sileroOptsResueltas = this._sileroOpts
      ? ((this._sileroOpts === true || this._sileroOpts === 'measure') ? {} : this._sileroOpts)
      : null;

    let infoWorker = null;
    this._worker = null;
    const transformersUrlParaWorker = this._loadOpts.transformersUrl
      ?? (this._loadOpts.transformers ? null : TRANSFORMERS_URL);
    if (!transformersUrlParaWorker) {
      console.warn('[kodec] a transformers module was injected but no transformersUrl: a live '
        + 'module cannot cross postMessage, so the worker cannot load it and is not attempted '
        + '—without this it would be silently replaced by the public CDN—. Transcription stays on the '
        + 'main thread. Pass transformersUrl if you also want the worker available.');
    } else {
      const bloqueoCsp = escuchaBloqueoCspDeWorker();
      try {
        const blob = new Blob([STT_WORKER_SRC], { type: 'application/javascript' });
        const url  = URL.createObjectURL(blob);
        try { this._worker = new Worker(url, { type: 'module' }); }
        finally { URL.revokeObjectURL(url); }
        let predescargado;
        if (preDescarga) {
          let r = null;
          try {
            r = await this._hablaConWorker({ cmd: 'prefetch', transformersUrl: _urlAbsoluta(transformersUrlParaWorker),
              model: this.model, modelHost: _urlAbsoluta(this._modelHost), files: ficherosEscalon,
              integrity: MODEL_INTEGRITY,
              wasmPaths: rutasWorker,
              expectedBytes: escalon ? Math.round((escalon.weightsMb + escalon.runtimeMb) * 1e6) : undefined });
          } catch (e) {
            this._abortaSiCerrado();
            throw e;
          }
          this._abortaSiCerrado();
          if (r?.reason === 'integrity') {
            const e =   (new Error('Kodec: the speech model does not match its integrity hash'));
            e.reason = 'integrity';
            throw e;
          }
          predescargado = r?.prefetched === true;
          this._predescarga = r ? { prefetched: predescargado, source: r.source ?? null, reason: r.reason ?? null,
                                    bytes: r.bytes ?? null } : null;
          marca('pre-pipeline');
        }
        infoWorker = await this._hablaConWorker({
          cmd: 'load',
          predescargado,
          conProgreso: !!this._onProgreso,
          transformersUrl: _urlAbsoluta(transformersUrlParaWorker),
          model: this.model, dtype: this.dtype, device: this.device,
          modelHost: _urlAbsoluta(this._modelHost),
          wasmPaths: rutasWorker,
          wasmPathsExplicito: _urlAbsoluta(this._wasmPathsEfectivas || null),
          sileroUrl: sileroOptsResueltas ? _urlAbsoluta(sileroOptsResueltas.url ?? SileroGate.DEFAULT_URL) : undefined,
          sileroThreshold: sileroOptsResueltas?.threshold,
          sileroMinRatio: sileroOptsResueltas?.minRatio,
        });
        if (infoWorker.device && infoWorker.device !== this.device) {
          console.warn(`[kodec] transcription falls back from ${this.device} to ${infoWorker.device} `
            + '(inside the worker). Text will still come out, but on a slower executor.');
          this.deviceFellBackFrom = this.device;
          this.device = infoWorker.device;
        }
        this._sileroListoWorker = !!infoWorker.sileroReady;
        this.artifact = infoWorker.artifact ?? null;
        this._fasesWorker = { importMs: infoWorker.msImportar ?? null,
                              sessionMs: infoWorker.msSesion ?? null,
                              siloMs: infoWorker.msSilero ?? null };
        if (this._sileroOpts && !this._sileroListoWorker) {
          console.warn('[kodec] sileroVad was requested but the Silero gate did not start inside the '
            + 'inference worker (check sileroUrl if you set it by hand). Transcription continues '
            + 'without that extra filter; `transcriber.sileroReady` confirms it.');
        }
      } catch (e) {
        this._worker?.terminate();
        this._worker = null;
        if (  (e)?.reason === 'integrity') throw e;
        this._abortaSiCerrado();
        this.workerFailedBecause = String(e?.message ?? e);
        this.workerBlockedByCsp = /blob:/i.test(this.workerFailedBecause)
          && /(content )?security policy|blocked|denied/i.test(this.workerFailedBecause);
        if (!this.workerBlockedByCsp && bloqueoCsp) {
          if (!bloqueoCsp.vista) await new Promise((r) => setTimeout(r, 0));
          this.workerBlockedByCsp = bloqueoCsp.vista;
        }
        const sinCaida = this._soloEnWorker && this.device !== 'webgpu';
        if (this.workerBlockedByCsp) {
          console.warn('[kodec] your Content-Security-Policy blocked the inference worker. Kodec '
            + 'creates it from a Blob URL, so it needs `blob:` in `worker-src` AND in `script-src` '
            + '— both are in MinSpecs.md, with the measurement behind them. Until they are there, '
            + 'transcription runs on the main thread and BLOCKS video for its whole duration: '
            + 'roughly 5 to 18 s per utterance on phones. It is not that this device '
            + 'cannot; it is that it is not allowed to. With allowWasmWorker it is not enabled at all '
            + 'instead, because that switch promises a worker. And check your audio: if your `script-src` '
            + 'lacks `blob:`, the AudioWorklet does not start either and you lose ALL audio features '
            + 'with no warning other than this one.');
        } else {
          console.warn('[kodec] the inference worker did not start (' + this.workerFailedBecause
            + (sinCaida ? '); with allowWasmWorker that switch promises a worker, so transcription is not '
              + 'enabled — on the main thread WASM would block video for each whole inference.'
              : '); transcription stays on the main thread and WILL BLOCK video for its duration.'));
        }
      } finally {
        bloqueoCsp?.retira();
      }
    }

    this._abortaSiCerrado();
    if (!this._worker && this.workerFailedBecause !== null && this._soloEnWorker && this.device !== 'webgpu') {
      if (this._intentoAbierto) { markSurvived(this._idIntento); this._intentoAbierto = false; }
      const err = new Error('allowWasmWorker promises the inference runs in a Worker, and the worker did '
        + 'not start (' + this.workerFailedBecause + '). Transcription is not enabled: on the main thread '
        + 'WASM would block video for each whole inference.');
      err.code = 'wasm-needs-worker';
      err.stage = 'stt-session';
      throw err;
    }
    if (!this._worker) {
      marca();
      this._etapas?.set('stt-library', 'running');
      const cargado = await loadTransformers({ ...this._loadOpts,
        transformersUrl: _urlAbsoluta(this._loadOpts.transformersUrl) });
      this._abortaSiCerrado();
      this._etapas?.set('stt-library', 'done');
      for (const st of ['stt-weights', 'stt-runtime', 'stt-session']) this._etapas?.set(st, 'running');
      if (this._onProgreso) this._etapas?.watch('stt-weights');
      const { pipeline, env } = cargado;
      Tensor = cargado.Tensor;
      const wasmPathsDeLaLibreria = env.backends?.onnx?.wasm?.wasmPaths;
      env.allowLocalModels = false;
      if (this._modelHost) env.remoteHost = _urlAbsoluta(this._modelHost);
      if (this._wasmPathsEfectivas) env.backends.onnx.wasm.wasmPaths = _urlAbsoluta(this._wasmPathsEfectivas);
      if (!this._wasmPathsEfectivas && env.backends?.onnx?.wasm) {
        const rutas = runtimeForDevice(this.device);
        if (rutas) env.backends.onnx.wasm.wasmPaths = rutas;
        if (esWebKit() === true && this.device === 'wasm') {
          const plano = plainArtifactFrom(env.backends.onnx.wasm.wasmPaths);
          if (plano) env.backends.onnx.wasm.wasmPaths = plano;
        }
      }
      if (this._proxy && env.backends?.onnx?.wasm) env.backends.onnx.wasm.proxy = true;
      if (this._proxy) {
        console.warn('[kodec] proxy: true does not work with transformers.js 4.2.0, not even serving '
          + 'the .wasm from your own origin: onnxruntime normalises the path before the import() '
          + 'inside its blob worker and fails at init() ("no available backend found"). It is not a '
          + 'question of where the binaries live. Inference will stay on the main thread.');
      }
      if (this.device === 'wasm') {
        console.warn('[kodec] transcription in WASM: the inference BLOCKS the main thread for its '
          + 'whole duration, so video capture does not slow down, it STOPS. With '
          + 'whisper-base/q4, stalls are roughly 5 to 18 s per utterance on phones without WebGPU, '
          + 'against about a second or less on devices with WebGPU. A hole that '
          + 'size invalidates the 10 s window heart rate needs. And `proxy: true` cannot be enabled on '
          + 'transformers.js 4.2.0 to move it to a worker.');
      }

      const intentos = [{ device: this.device, dtype: this.dtype }];
      if (this.device === 'webgpu') {
        intentos.push({ device: 'wasm', dtype: this.dtype, why: 'webgpu no arrancó' });
      }
      let ultimoError = null;
      for (const intento of intentos) {
        try {
          if (intento.device !== this.device) {
            if (!this._wasmPathsEfectivas && env.backends?.onnx?.wasm) {
              const rutas = runtimeForDevice(intento.device);
              env.backends.onnx.wasm.wasmPaths = rutas ?? wasmPathsDeLaLibreria;
            }
          }
          this._asr = await pipeline('automatic-speech-recognition', this.model, {
            device: intento.device,
            dtype: intento.dtype,
            progress_callback: this._onProgreso ? ((pr) => this._onProgreso(pr)) : undefined,
          });
          if (intento.device !== this.device) {
            console.warn(`[kodec] transcription falls back from ${this.device} to ${intento.device}: `
              + `${ultimoError}. Text will still come out, but the inference will compete with the `
              + 'main thread, and through it with video capture.');
            this.device = intento.device;
            this.dtype = intento.dtype;
            this.deviceFellBackFrom = intentos[0].device;
          }
          ultimoError = null;
          break;
        } catch (err) {
          ultimoError = String(err?.message ?? err);
          this._asr = null;
        }
        if (this._cerrado) break;
      }
      this._abortaSiCerrado();
      if (!this._asr) {
        if (!this._modelExplicito) { markSurvived(this._idIntento); this._intentoAbierto = false; }
        throw new Error(`KodecTranscriber: could not create the session with any executor. `
                      + `Last error: ${ultimoError}`);
      }
      for (const st of ['stt-weights', 'stt-runtime', 'stt-session']) this._etapas?.done(st);
    }
    if (!this._modelExplicito) { markSurvived(this._idIntento); this._intentoAbierto = false; }
    const gc = this._worker
      ? { is_multilingual: infoWorker.esMultilingue,
          lang_to_id: infoWorker.esMultilingue
            ? Object.fromEntries(infoWorker.validLanguages.map((v) => [v, 1])) : undefined }
      : this._asr?.model?.generation_config;
    this._monolingual = gc ? (gc.is_multilingual === false || !gc.lang_to_id) : /[._-]en/i.test(this.model);
    if (this._monolingual && this.language && this.language !== 'english') {
      console.warn(`[kodec] ${this.model} is an English-only model: language='${this.language}' `
                 + 'is ignored. Use a multilingual model for other languages.');
    }

    this._resolverIdioma(gc);
    this._gcIdioma = gc;

    if (this._sileroOpts && !this._worker) {
      this._etapas?.set('vad', 'running');
      try {
        this._silero = await new SileroGate(sileroOptsResueltas).init(this._asr?.model?.sessions?.model, Tensor);
        this._etapas?.done('vad');
      } catch (err) {
        this._etapas?.fail('vad', 'error');
        console.warn('[kodec] Silero VAD could not be loaded, continuing without it: '
                   + (err?.message ?? err));
        this._silero = null;
      }
    }
    this._abortaSiCerrado();
    if (!this._sileroOpts) this._etapas?.skip('vad', 'not-requested');
    const res = this._progreso ? this._progreso.summary : { files: 0, bytesLoaded: null, totalKnown: null };
    this.modelLoad = {
      ms: Math.round((globalThis.performance ?? Date).now() - t0Carga),
      importMs:  this._fasesWorker?.importMs  ?? null,
      sessionMs: this._fasesWorker?.sessionMs ?? null,
      files: res.files, bytesLoaded: res.bytesLoaded, totalKnown: res.totalKnown,
    };
    return this;
  }

  _hablaConWorker(msg, transfer = [], alId = null) {
    const w = this._worker;
    if (!w) return Promise.reject(new Error('no worker'));
    this._llamadasEnVuelo ??= new Map();
    if (!w.onmessage) this._instalaManejadoresWorker(w);
    const id = (this._msgSeq = (this._msgSeq ?? 0) + 1);
    alId?.(id);
    return new Promise((res, rej) => {
      this._llamadasEnVuelo.set(id, { res, rej });
      w.postMessage({ ...msg, id }, transfer);
    });
  }

  _instalaManejadoresWorker(w) {
    this._llamadasEnVuelo ??= new Map();
    {
      w.onmessage = ({ data }) => {
        if (data && data.progreso) { this._onProgreso?.(data.progreso); return; }
        if (data && data.etapa) {
          const { stage, status, vigila, ...extra } = data.etapa;
          if (!ETAPAS_VOZ.includes(stage)) return;
          if (status === 'bytes') this._etapas?.bytes(stage, extra.bytes, extra.total ?? null);
          else this._etapas?.set(stage, status, extra);
          if (vigila) this._etapas?.watch(stage);
          return;
        }
        const { id, ok, error, ...resto } = data ?? {};
        const p = this._llamadasEnVuelo.get(id);
        if (!p) return;
        this._llamadasEnVuelo.delete(id);
        ok ? p.res(resto) : p.rej(new Error(error));
      };
      w.onerror = (ev) => {
        const err = new Error('the inference worker failed: ' + (ev?.message ?? 'no message'));
        for (const p of this._llamadasEnVuelo.values()) p.rej(err);
        this._llamadasEnVuelo.clear();
        try { w.terminate(); } catch {   }
        if (this._worker === w) this._worker = null;
        this._workerMurio = true;
        try { this._onMuerte?.(); } catch {   }
      };
    }
  }

  get usesWorker() { return !this._cediendo && !!this._worker; }

  get sileroReady() {
    if (this._cediendo) return false;
    return this._worker ? !!this._sileroListoWorker : !!this._silero;
  }

  static _medidorConfianza(specialLimit = 50257) {
    return makeMeter(specialLimit);
  }

  _reaplicaEjecucion({ language, vad = {}, minAvgLogprob = -1.0, repetitionLoop = true,
                       diarization = false, onTranscript = null }) {
    this._idiomaPedido = language;
    this.language = language ?? null;
    if (this._gcIdioma !== undefined) this._resolverIdioma(this._gcIdioma);
    this._vadOpts = vad ?? {};
    this._minAvgLogprob = minAvgLogprob;
    this._repeticion = (repetitionLoop === false || repetitionLoop === null) ? null
      : (repetitionLoop === true ? {} : { ...repetitionLoop });
    this._diarizer = diarization ? new OnlineDiarizer(diarization === true ? {} : diarization) : null;
    this._onTranscript = onTranscript;
    if (this.modelLoad) this.modelLoad = { ...this.modelLoad, prepared: true };
  }

  _resolverIdioma(gc) {
    const validos = gc?.lang_to_id
      ? new Set(Object.keys(gc.lang_to_id).map((k) => k.replace(/[<>|]/g, '')))
      : null;
    if (this._monolingual) {
      this.language = null;
      this.languageSource = 'monolingual';
      return;
    }
    if (typeof this._idiomaPedido === 'string' && this._idiomaPedido) {
      const pedido = this._idiomaPedido.trim();
      const sinRegion = pedido.includes('-') ? pedido.split('-')[0] : pedido;
      const pareceCodigo = /^[a-z]{2,3}$/i.test(sinRegion);
      if (pareceCodigo && validos && validos.size > 0 && !validos.has(sinRegion.toLowerCase())) {
        console.warn(`[kodec] language: "${pedido}" is not among the ${validos.size} languages this `
          + 'model declares, so every inference would throw. Autodetection is used instead, which is '
          + 'worse but works. Check the language code.');
        this.language = null;
        this.languageSource = 'autodetect';
        return;
      }
      if (sinRegion !== pedido) {
        console.warn(`[kodec] language: "${pedido}" carries a region and Whisper rejects it with an `
          + `exception. "${sinRegion}" is used instead. If your configuration uses BCP-47 tags, `
          + 'this is what stops every inference from failing.');
      }
      this.language = sinRegion;
      this.languageSource = 'explicit';
      return;
    }
    if (this._idiomaPedido === null) {
      this.languageSource = 'autodetect';
      console.warn('[kodec] language: null asks for autodetection, and Whisper\'s autodetection is '
        + 'NOT reliable with the short utterances the VAD produces (2-6 s): it can return the '
        + 'text TRANSLATED into English with nothing failing. Pass `language`, or declare the language '
        + 'in <html lang> so it is picked up from there.');
      return;
    }
    const dePagina = pageLanguage(validos);
    if (dePagina) {
      this.language = dePagina;
      this.languageSource = 'page';
    } else {
      this.language = null;
      this.languageSource = 'autodetect';
      console.warn('[kodec] the page language could not be determined (neither <html lang> nor '
        + 'navigator.language gives one the model knows), so autodetection is used — and with short '
        + 'speech that returns the text translated into English. Pass an explicit `language`.');
    }
  }

  async transcribe(float32_16k, { language = this.language, raw = false, conSilero = false,
                                  reintento = false, cortable = false } = {}) {
    if (!this._asr && !this._worker) {
      throw new Error(this._workerMurio
        ? 'KodecTranscriber: the inference worker died mid-session and there is no recovery — '
        + 'create a new instance and call init() again'
        : 'KodecTranscriber: call init() before transcribe()');
    }
    const opts = this._monolingual ? {}
               : (language ? { language, task: 'transcribe' } : { task: 'transcribe' });
    const specialLimit = this._asr?.model?.generation_config?.eos_token_id ?? 50257;
    const medidor = KodecTranscriber._medidorConfianza(specialLimit);
    const cortador = makeCutter(specialLimit, () => this._cortado());
    const porWorker = !!this._worker;
    let idWorker = null;
    const paron = stallMeter();
    const t0 = performance.now();
    let t1 = null;
    let out;
    const pedirSilero = conSilero && !!this._sileroOpts;
    try {
      out = this._worker
        ? await this._hablaConWorker({ cmd: 'infer', audio: float32_16k,
                                       language: opts.language, task: opts.task,
                                       conSilero: pedirSilero,
                                       sileroDiscards: pedirSilero && this._sileroOpts !== 'measure' },
                                     [], cortable ? (id) => { idWorker = id; this._idsCortables.add(id); } : null)
        : { texto: (await this._cuentaRun(this._asr(float32_16k, { ...opts,
              logits_processor: cortable ? [medidor.processor, cortador.processor] : [medidor.processor] }))).text };
      t1 = performance.now();
    } finally {
      if (idWorker !== null) this._idsCortables.delete(idWorker);
      await paron.cierra();
    }
    if (porWorker ? out?.cut : cortador.cut) {
      const err = new Error('KodecTranscriber closed');
      err.porCierre = true;
      throw err;
    }
    this.lastCost = { stallMs: paron.worstMs,
                         inferenceMs: Math.round((t1 ?? performance.now()) - t0),
                         executor: this.device, ocultaMs: paron.ocultaMs };
    if (reintento) this.lastCost.retry = true;
    this._onCost?.(this.lastCost);
    this.lastAvgLogprob = this._worker ? out.avgLogprob : medidor.result;
    this.lastTokens      = this._worker ? out.tokens     : medidor.tokens;
    if (this._worker && pedirSilero) {
      this.lastSilero = out.sileroError ? { error: out.sileroError } : (out.silero ?? null);
    }
    return raw ? (out.texto || '') : KodecTranscriber._limpiar(out.texto || '');
  }

  static _limpiar(texto) {
    let t = texto.replace(/[♪♫♬♩]+/g, ' ');
    t = t.replace(/\[([^\[\]]*)\]|\(([^()]*)\)|\*([^*]*)\*|<([^<>]*)>/g, (m, a, b, c, d) => {
      const dentro = (a ?? b ?? c ?? d ?? '').trim();
      return KodecTranscriber._esAnotacion(dentro) ? ' ' : m;
    });
    return t.replace(/\s+([,.;:!?…])/g, '$1').replace(/\s{2,}/g, ' ').trim();
  }

  static _esAnotacion(dentro) {
    if (!dentro) return false;
    if (/^[A-Z][A-Z_]*_[A-Z_]*$/.test(dentro)) return true;

    const norm = dentro.toLowerCase().replace(/[_\s]+/g, ' ').trim();
    if (_ANOTACIONES.has(norm)) return true;

    const palabras = norm.split(' ');
    if (palabras.length > 4) return false;
    for (const lema of _ANOTACIONES) {
      if (!lema.includes(' ') && palabras.includes(lema)) return true;
    }
    return false;
  }


  async transcribeUrl(url, opts = {}) {
    const buf = await (await fetch(url)).arrayBuffer();
    return this.transcribe(await decode16kMono(buf), opts);
  }


  _inferenciaFueraDelHilo() { return !!this._worker; }

  async _reintentaPorMitades(utt, utt16k, srcRate, base, utteranceSeq, silero = null) {
    if (utt.closedBy !== 'max-length' || !this._inferenciaFueraDelHilo()) return null;
    const original = this.lastCost;
    if (!original || !(original.inferenceMs <= this._topeReintentoMs)) return null;
    this.stats.retriedSplit++;
    const mitad16 = Math.floor(utt16k.length / 2);
    const mitadSrc = Math.round(mitad16 * srcRate / 16000);
    const mitades = [
      { pcm: utt16k.subarray(0, mitad16), desde: utt.startSample, hasta: utt.startSample + mitadSrc },
      { pcm: utt16k.subarray(mitad16), desde: utt.startSample + mitadSrc, hasta: utt.endSample },
    ];
    const toMs = this._sampleToEpochMs;
    const buenas = [];
    try {
      for (const m of mitades) {
        const crudo = await this.transcribe(m.pcm, { raw: true, reintento: true, cortable: true });
        this._cortaSiCerrado();
        const text = KodecTranscriber._limpiar(crudo);
        const avgLogprob = this.lastAvgLogprob;
        const cuando = { utteranceSeq, retried: true, closedBy: 'max-length',
                         startMs: toMs ? toMs(base + m.desde) : null,
                         endMs: toMs ? toMs(base + m.hasta) : null,
                         spokenMs: (m.hasta - m.desde) / srcRate * 1000 };
        const bucle = (text && this._repeticion) ? detectRepetitionLoop(text, this._repeticion) : null;
        if (bucle) {
          this.stats.discardedRepetitionLoop++;
          this._onDiscarded?.({ text, reason: 'repetition-loop', avgLogprob, silero,
                                repetition: bucle, ...cuando });
          continue;
        }
        if (!text) {
          if (crudo && crudo.trim()) {
            this.stats.discardedAnnotationOnly++;
            this._onDiscarded?.({ text: crudo, reason: 'only-annotation', avgLogprob, silero, ...cuando });
          } else {
            this.stats.discardedLowConfidence++;
            this._onDiscarded?.({ text: '', reason: 'low-confidence', avgLogprob, silero, ...cuando });
          }
          continue;
        }
        if (avgLogprob !== null && avgLogprob < this._minAvgLogprob) {
          this.stats.discardedLowConfidence++;
          this._onDiscarded?.({ text, reason: 'low-confidence', avgLogprob, silero, ...cuando });
          continue;
        }
        buenas.push({ text, avgLogprob, startMs: cuando.startMs, endMs: cuando.endMs,
                      spokenMs: cuando.spokenMs });
      }
    } finally {
      this.lastCost = original;
    }
    return { buenas };
  }

  async _emit(utt, srcRate) {
    const base = this._sampleBase;
    const tEncolado = performance.now();
    const costeAlEncolar = this.lastCost;
    this.pending++;
    const utteranceSeq = this._uttSeq++;
    this._chain = (this._chain || Promise.resolve()).catch(() => {}).then(async () => {
      let revento = false;
      let yaEmitidaLatencia = false;
      let discarded = true;
      let reintentoMs = 0;
      const cierraLatencia = () => {
        if (revento) return;
        const latencyMs = Math.round(performance.now() - tEncolado) + (utt.closingWaitMs ?? 0);
        if (this.lastCost) this.lastCost.latencyMs = latencyMs;
        const infMs = this.lastCost && this.lastCost !== costeAlEncolar
          ? (this.lastCost.inferenceMs ?? null) : null;
        this._onLatencia?.({ latencyMs,
                             deviceCostMs: infMs === null
                               ? null : infMs + (utt.closingWaitMs ?? 0),
                             queueWaitMs: infMs === null ? null
                               : Math.max(0, latencyMs - infMs - (utt.closingWaitMs ?? 0) - reintentoMs),
                             retryMs: reintentoMs,
                             closedBy: utt.closedBy ?? null,
                             inferenceMs: infMs,
                             closingWaitMs: utt.closingWaitMs ?? 0,
                             discarded, executor: this.device,
                             utteranceSeq });
        return latencyMs;
      };
      try {
      this._cortaSiCerrado();
      const toMs = this._sampleToEpochMs;
      let startMs = toMs ? toMs(base + utt.startSample) : null;
      let endMs   = toMs ? toMs(base + utt.endSample)   : null;
      let spokenMs = (utt.endSample - utt.startSample) / srcRate * 1000;
      const cuando = { utteranceSeq, startMs, endMs, spokenMs, closedBy: utt.closedBy ?? null };
      let reintentada = false;
      const utt16k = resampleTo16k(utt.samples, srcRate);
      let silero = null;
      if (this._silero) {
        try {
          silero = await this._silero.judge(utt16k);
          this._cortaSiCerrado();
          this.lastSilero = silero;
          if (this._sileroOpts !== 'measure' && !silero.accepted) {
            this.stats.discardedBySilero++;
            this._onDiscarded?.({ text: '', reason: 'silero-vad', silero, ...cuando });
            return;
          }
        } catch (err) {
          if (  (err)?.porCierre) throw err;
          silero = { error: String(err?.message ?? err) };
        }
      }
      const crudo = await this.transcribe(utt16k, { raw: true, conSilero: true, cortable: true });
      this._cortaSiCerrado();
      this._ultimaFallo = false;
      if (this._worker && this._sileroOpts) {
        silero = this.lastSilero;
        if (silero && this._sileroOpts !== 'measure' && silero.accepted === false) {
          this.stats.discardedBySilero++;
          this._onDiscarded?.({ text: crudo, reason: 'silero-vad', silero, ...cuando });
          return;
        }
      }
      let text = KodecTranscriber._limpiar(crudo);
      let avgLogprob = this.lastAvgLogprob;
      this._contabilizaConfianza(avgLogprob);
      const bucle = (text && this._repeticion) ? detectRepetitionLoop(text, this._repeticion) : null;
      if (bucle) {
        this.stats.discardedRepetitionLoop++;
        this._onDiscarded?.({ text, reason: 'repetition-loop', avgLogprob, silero, repetition: bucle,
                                ...cuando });
        return;
      }
      if (text && this._minAvgLogprob !== null && avgLogprob !== null
          && avgLogprob < this._minAvgLogprob) {
        const tReintento = performance.now();
        const rescate = await this._reintentaPorMitades(utt, utt16k, srcRate, base, utteranceSeq, silero);
        this._cortaSiCerrado();
        if (rescate) reintentoMs = Math.round(performance.now() - tReintento);
        if (rescate?.buenas.length) {
          const buenas = rescate.buenas;
          text = buenas.map((m) => m.text).join(' ');
          const medidas = buenas.map((m) => m.avgLogprob).filter((x) => x !== null);
          avgLogprob = medidas.length ? medidas.reduce((a, x) => a + x, 0) / medidas.length : null;
          startMs = buenas[0].startMs;
          endMs = buenas[buenas.length - 1].endMs;
          spokenMs = buenas.reduce((a, m) => a + m.spokenMs, 0);
          this.stats.recoveredMs += Math.round(spokenMs);
          reintentada = true;
        } else if (!rescate) {
          this.stats.discardedLowConfidence++;
          this._onDiscarded?.({ text, reason: 'low-confidence', avgLogprob, silero, ...cuando });
          return;
        } else {
          return;
        }
      }
      if (!text) {
        if (crudo && crudo.trim()) {
          this.stats.discardedAnnotationOnly++;
          this._onDiscarded?.({ text: crudo, reason: 'only-annotation', avgLogprob, silero, ...cuando });
        } else {
          this.stats.discardedEmpty++;
        }
        return;
      }
      this.stats.emitted++;
      const speaker = this._diarizer ? this._diarizer.assignUtterance(utt16k, 16000) : null;
      if (startMs === null && !this._avisoSinReloj) {
        this._avisoSinReloj = true;
        console.warn('[kodec] transcript with no timestamps: startMs/endMs are null. The text is '
          + 'valid; what is missing is the audio clock anchor. Do NOT use them in arithmetic without '
          + 'checking — `null - x` is 0, and 0 as an epoch is 1970.');
        this._onNoClock?.();
      }
      const item = { text, lang: this.language, final: true, speaker,
                     utteranceSeq, startMs, endMs, spokenMs,
                     avgLogprob,
                     silero };
      item.closedBy = utt.closedBy ?? null;
      item.retried = reintentada;
      discarded = false;
      item.latencyMs = cierraLatencia();
      yaEmitidaLatencia = true;
      this._pending.push(item);
      this._sesion.push(item);
      if (this._onTranscript) this._onTranscript(item);
      } catch (e) {
        revento = true;
        throw e;
      } finally {
        if (!yaEmitidaLatencia) cierraLatencia();
        this.pending = Math.max(0, this.pending - 1);
      }
    }).catch((err) => {
      if (err?.porCierre || this._cortado()) return;
      this.stats.inferenceErrors++;
      this._ultimaFallo = true;
      if (this._onError) this._onError(err);
      else console.error('[kodec] failed transcribing an utterance:', err);
    });
    return this._chain;
  }

  async pushAudio(float32, srcRate = 16000, startSample = null) {
    if (this._paused) return;
    if (!this._vad || this._srcRate !== srcRate) {
      this._srcRate = srcRate;
      this._vad = new VadChunker({ ...this._vadOpts, sampleRate: srcRate,
        onDiscard: (info) => this._onDiscardedVad?.(info) });
      this._sampleBase = startSample ?? 0;
    }
    for (const u of this._vad.push(float32)) await this._emit(u, srcRate);
  }

  setSampleClock(fn) { this._sampleToEpochMs = fn; }


  pause()  { this._paused = true; }

  resume() {
    this._paused = false;
    this._acumulaVadStats();
    this._vad = null;
  }

  _acumulaVadStats() {
    const v = this._vad;
    const st = v?.stats;
    if (!st) return;
    for (const k of Object.keys(st)) {
      this._vadStatsAcum[k] = (this._vadStatsAcum[k] ?? 0) + st[k];
    }
    if (typeof v.threshold === 'number') this._vadThresholdUltimo = v.threshold;
    if (typeof v._noiseFloor === 'number') this._vadNoiseFloorUltimo = v._noiseFloor;
  }

  get vadStats() {
    const vivo = this._vad?.stats ?? {};
    const total = { ...this._vadStatsAcum };
    for (const k of Object.keys(vivo)) total[k] = (total[k] ?? 0) + vivo[k];
    const th = this._vad ? this._vad.threshold : this._vadThresholdUltimo;
    const nf = this._vad ? this._vad._noiseFloor : this._vadNoiseFloorUltimo;
    if (typeof th === 'number') total.threshold = th;
    if (typeof nf === 'number') total.noiseFloor = nf;
    return total;
  }

  _contabilizaConfianza(avgLogprob) {
    if (avgLogprob === null || avgLogprob === undefined) {
      this.stats.confidenceUnmeasurable++;
      if (this._minAvgLogprob !== null && this.stats.confidenceMeasured === 0
          && !this._avisoConfianzaDado) {
        this._avisoConfianzaDado = true;
        console.warn(`[kodec] the confidence filter you asked for (minAvgLogprob=`
          + `${this._minAvgLogprob}) cannot measure with this model: it reports no per-utterance `
          + 'logprob, so nothing is being filtered. This warns once per transcriber instance — a '
          + 'session gated in segments releases and recreates it, so you may see this again on the '
          + 'next segment. Read transcriptionStats.confidenceFilter.');
      }
      return;
    }
    this.stats.confidenceMeasured++;
  }

  get confidenceFilter() {
    if (this._minAvgLogprob === null || this._minAvgLogprob === undefined) return 'off';
    if (this.stats.confidenceMeasured > 0) return 'active';
    if (this.stats.confidenceUnmeasurable > 0) return 'inoperative';
    return 'active';
  }

  async flush({ timeoutMs = 15000 } = {}) {
    const work = (async () => {
      if (this._vad) {
        const u = this._vad.flush();
        if (u) await this._emit(u, this._srcRate);
      }
      await (this._chain || Promise.resolve());
    })();
    let timer;
    const deadline = new Promise((r) => { timer = setTimeout(r, timeoutMs); });
    try { await Promise.race([work, deadline]); } finally { clearTimeout(timer); }
  }

  takeDelta() {
    const items = this._pending;
    this._pending = [];
    if (!items.length) return null;
    return {
      text:     items.map((i) => i.text).join(' ').trim(),
      startMs:  items[0].startMs,
      endMs:    items[items.length - 1].endMs,
      spokenMs: items.reduce((a, i) => a + i.spokenMs, 0),
      items,
    };
  }

  sessionSpeech() {
    const items = this._sesion;
    const conTiempo = items.filter((i) => typeof i.startMs === 'number');
    const logprobs = items.map((i) => i.avgLogprob).filter((v) => typeof v === 'number');
    return {
      language: this.languageSource === 'autodetect' ? null : (this.language ?? null),
      accuracy: null,
      text: items.map((i) => i.text).join(' ').trim(),
      list: [],
      spokenMs: items.reduce((a, i) => a + (i.spokenMs ?? 0), 0),
      startMsEpoch: conTiempo.length ? conTiempo[0].startMs : null,
      endMsEpoch: conTiempo.length ? conTiempo[conTiempo.length - 1].endMs : null,
      timesIn: 'epoch',
      utterances: items.length,
      avgLogprobMean: logprobs.length
        ? logprobs.reduce((a, v) => a + v, 0) / logprobs.length : null,
    };
  }

  olvidaSesion() { this._sesion = []; }

  async endStream() {
    return this.flush();
  }

  dispose() {
    this._paused  = true;
    this._pending = [];
    this._liquidaCola();
    this._cerrado = true;
    try { this._etapas?.dispose(); } catch {   }
    try { this._esperaTurno?.abort(); } catch {   }
    try { this._worker?.terminate(); } catch {   }
    this._worker = null;
    if (this._llamadasEnVuelo) {
      const err = new Error('KodecTranscriber disposed');
      err.porCierre = true;
      for (const p of this._llamadasEnVuelo.values()) p.rej(err);
      this._llamadasEnVuelo.clear();
    }
    KodecTranscriber._sueltaSesiones(this._asr, this._silero,
      Promise.allSettled([this._chain, ...this._runsVivos]));
    this._asr = null;
    if (this._vad) this._acumulaVadStats();
    this._vad = null;
    this._diarizer = null;
    this._silero = null;
    this._sileroListoWorker = null;
  }
}

export class Kodec extends EventTarget {
  #faceLandmarker = null;
  #caraPreparada = false;
  #handLandmarker = null;
  #poseLandmarker = null;
  #ws          = null;
  #seq          = 0;
  #audioSeq     = 0;
  #localTranscriber = null;
  #running      = false;
  #audioData   = _audioDataVacio();
  #audioCtx    = null;
  #audioAnchor = null;
  #audioAnchorTimer = null;
  #audioProcessing = { agc: AQ_UNKNOWN, ns: AQ_UNKNOWN, ec: AQ_UNKNOWN, trust: 0 };
  #fpsX100 = 0;
  #dropTotal = 0;
  #dropVentana = 0;
  #dropParcial = 0;
  #recortadosTotal = 0;
  #tramasVentana = 0;
  #ventanaT0 = 0;
  #timerCalidad = null;
  #audioWorklet = null;
  #audioTrack  = null;
  #audioStartError = null;
  #sessionId   = null;
  #externalSessionId = null;
  #lastFrameTs = 0;
  #nextDue = 0;
  #reconnectTimer = null;
  #wallClockOffset = 0;
  #videoClockOffset = null;
  #videoOffsetSamples = 0;
  #captureMode = null;
  #videoEl     = null;
  #rvfcHandle  = null;
  #rvfcTsField = null;
  #stallTimer  = null;
  #stallVisibilidad = null;
  #arrancando = false;
  #habilitando = null;
  #transcriptorCargando = null;
  #fichaHabilitando = null;
  #cargaDeVoz = null;
  #generacionInit = 0;
  #paradas = 0;
  #corteArranque = null;
  #cortaEsperaAudio = null;
  #offline       = false;
  #origenEpochMs = 0;
  #ultimoPtsMs   = -Infinity;
  #salidaFrame   = null;
  #enProcessFrame = false;
  #pistaAbort = null;
  #sessionToken = null;
  #offscreen        = null;
  #offscreenCtx     = null;
  #correctionCanvas = null;
  #correctionCtx    = null;
  #prevFaceBbox     = null;
  #lastFaceLuma     = null;
  #lastGamma        = { applied: false, gamma: 0 };
  #costeAcumuladoMs   = 0;
  #historialCoste     = [];
  #historialLatencia  = [];
  #transcriptorCerrado = null;
  #tramosCerrados = [];
  #juzgarElCoste = false;
  #transcripcionDesde = 0;
  #fpsAlHabilitar = null;
  #cutBy = null;
  #cutsTotal = 0;
  #arranqueDeTranscripcion = null;
  #aprendidoAlArrancar = null;
  #latencias = [];
  #latenciasJuzgadas = 0;
  #latenciasExcedidas = 0;
  #latenciasFueraPorDescarte = 0;
  #latenciasTrasCorte = 0;
  #latenciasSinMagnitud = 0;
  #ventanaFpsCerrada = false;
  #fpsVisibles = [];
  #ventanaOculta = false;
  #oyenteVisibilidadCalidad = null;
  #packDriftLogged  = false;
  #endpoint;
  #visionUrl;
  #wasmUrl;
  #faceModelUrl;
  #handModelUrl;
  #poseModelUrl;
  #skipWs;
  #fps;
  #capture;
  #delegate;
  #delegateUsed = null;
  #models;
  #prepared = null;
  #esperandoVozDelHandle = null;
  #keepUnadopted = false;
  #keepModels = false;
  #ultimoTsMp = 0;
  #ultimoAvanceTs = 0;
  #tsMpInicial = 0;
  #baseTsSesion = null;
  #caidaCara = null;
  #etapasCara = {};
  #intentosDesdeParada = 0;
  #cfgVoz = null;
  #transcripcionVoz = null;
  #etapasVoz = {};
  #vozAparcada = null;
  #transcriptorDrenando = null;
  #asaAparcada = null;
  #dropSeguidos = 0;
  #procesadosDesdeCarga = 0;
  #recargasSesion = 0;
  #codigoPerdida = null;
  #recargando = false;
  #corteRecarga = null;
  #recargaFallo = false;
  #limitesArranque = null;
  static _caidasCaraPerdida = 10;
  #apagandoPorVeto = false;
  #vozVetada = false;
  static _topeQuietudMs = 45000;

  constructor(endpoint, options = {}) {
    super();
    if (options.prepared != null && !(options.prepared instanceof KodecPrepared)) {
      throw new TypeError('Kodec: options.prepared must be what Kodec.prepare() returned');
    }
    this.#prepared     = options.prepared ?? null;
    this.#keepUnadopted = !!options.keepUnadopted;
    this.#keepModels    = !!options.keepModels;
    this.#endpoint     = endpoint;
    this.#visionUrl    = options.visionUrl  ?? VISION_URL;
    this.#wasmUrl      = options.wasmUrl    ?? WASM_URL;
    this.#faceModelUrl = options.faceModel  ?? FACE_MODEL;
    this.#handModelUrl = options.handModel  ?? HAND_MODEL;
    this.#poseModelUrl = options.poseModel  ?? POSE_MODEL;
    this.#skipWs       = options.skipWs     ?? true;
    if (options.skipWs === undefined && endpoint) {
      console.warn('[kodec] an endpoint was given but skipWs is not set: since 5.0.0 it defaults to '
        + 'true, so no WebSocket will be opened. Pass { skipWs: false } to connect.');
    }
    this.#fps          = (options.fps > 0 ? options.fps : null) ?? TARGET_FPS;
    this.#sessionToken = options.token      ?? null;
    this.#capture      = options.capture    ?? 'auto';
    this.#delegate     = options.delegate   ?? 'auto';
    const m = options.models ?? {};
    if ('face' in m) {
      console.warn('[kodec] models.face is ignored: the face is always loaded. Without it there is '
                 + 'no affect, no bbox for rPPG, and no gamma correction.');
    }
    this.#models = { face: true, hands: m.hands === true, body: m.body === true };
    if (this.#models.hands === false && options.handModel) {
      console.warn('[kodec] handModel is unused: models.hands is off.');
    }
    if (this.#models.body === false && options.poseModel) {
      console.warn('[kodec] poseModel is unused: models.body is off.');
    }
    this.#externalSessionId = _asUuid(options.sessionId);
  }

  #resolveCaptureMode() { return resolveCaptureRoute(this.#capture); }

  setSessionToken(token) {
    this.#sessionToken = token ?? null;
    if (this.#running && this.#ws) {
      try { this.#ws.close(1000); } catch {   }
    }
  }

  #dispatch(type, detail = null) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  #aceptaFotograma(now, interval) {
    if (this.#nextDue === 0) { this.#nextDue = now + interval; return true; }
    if (now < this.#nextDue - interval * 0.25) { this.#recortadosTotal++; return false; }
    this.#nextDue += interval;
    if (this.#nextDue <= now) this.#nextDue = now + interval;
    return true;
  }

  #arrancaCalidadCaptura() {
    this.#fpsX100 = 0; this.#dropTotal = 0; this.#dropVentana = 0; this.#recortadosTotal = 0;
    this.#ventanaFpsCerrada = false;
    this.#dropParcial = 0; this.#tramasVentana = 0;
    this.#ventanaT0 = performance.now();
    this.#fpsVisibles = [];
    this.#retiraOyenteCalidad();
    const oculta = () => globalThis.document?.hidden === true;
    this.#ventanaOculta = oculta();
    this.#oyenteVisibilidadCalidad = () => { if (oculta()) this.#ventanaOculta = true; };
    globalThis.document?.addEventListener?.('visibilitychange', this.#oyenteVisibilidadCalidad);
    clearInterval(this.#timerCalidad);
    this.#timerCalidad = setInterval(() => {
      const ahora = performance.now();
      const seg = (ahora - this.#ventanaT0) / 1000;
      this.#cierraVentanaCalidad(seg > 0 ? this.#tramasVentana / seg : 0, ahora);
    }, VENTANA_CALIDAD_MS);
  }

  #cierraVentanaCalidad(fps, ahora = performance.now()) {
    this.#fpsX100    = Math.min(FPS_MAX_X100, Math.round(fps * FPS_ESCALA));
    this.#ventanaFpsCerrada = true;
    if (!this.#ventanaOculta) {
      this.#fpsVisibles.push(this.#fpsX100 / FPS_ESCALA);
      if (this.#fpsVisibles.length > VENTANAS_BASE) this.#fpsVisibles.shift();
    }
    this.#ventanaOculta = globalThis.document?.hidden === true;
    this.#dropVentana = Math.min(U16_MAX, this.#dropParcial);
    this.#tramasVentana = 0; this.#dropParcial = 0; this.#ventanaT0 = ahora;
    this.#dispatch('capture-quality', this.captureQuality);
  }

  #retiraOyenteCalidad() {
    if (this.#oyenteVisibilidadCalidad) {
      globalThis.document?.removeEventListener?.('visibilitychange', this.#oyenteVisibilidadCalidad);
      this.#oyenteVisibilidadCalidad = null;
    }
  }

  #fpsBase() {
    const v = [...this.#fpsVisibles].sort((a, b) => a - b);
    if (v.length === 0) return this.captureQuality.fps ?? null;
    const m = v.length >> 1;
    return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  }

  async #esperaVentanaQueCaduque(alEsperar) {
    if (leeRegistro()?.veto?.provisional !== true) return;
    alEsperar?.();
    const hasta = performance.now() + ESPERA_VETO_PROVISIONAL_MS;
    while (this.#running && !(tolerableStallMs(this.captureQuality.fps) > 0)
           && performance.now() < hasta) {
      await new Promise((r) => setTimeout(r, 100));
    }
  }

  get captureQuality() {
    const D = { [DELEGATE_CPU]: 'CPU', [DELEGATE_GPU]: 'GPU' };
    return {
      fps: this.#ventanaFpsCerrada ? this.#fpsX100 / FPS_ESCALA : null,
      delegate: D[this.#delegadoCodigo()] ?? null,
      capture: this.#captureMode ?? null,
      droppedWindow: this.#dropVentana,
      droppedTotal: this.#dropTotal,
      cappedTotal: this.#recortadosTotal,
    };
  }

  get droppedFrames() { return this.#dropTotal; }

  #delegadoCodigo() {
    return this.#delegateUsed === 'GPU' ? DELEGATE_GPU
         : this.#delegateUsed === 'CPU' ? DELEGATE_CPU
         : DELEGATE_UNKNOWN;
  }

  #calidadCapturaCable() {
    return {
      delegate: this.#delegadoCodigo(),
      capture: this.#captureMode === 'mstp' ? CAPTURE_MSTP
             : this.#captureMode === 'rvfc' ? CAPTURE_RVFC
             : CAPTURE_UNKNOWN,
      fpsX100:    this.#fpsX100,
      dropWindow: this.#dropVentana,
      dropTotal:  this.#dropTotal,
    };
  }

  async init(limits) {
    const l = normalizeLoadLimits(limits);
    const generacion = ++this.#generacionInit;
    this.#dispatch('status', 'loading');
    const etapas = {};
    let caida = null;
    const tracker = makeStageTracker({ emit: (d) => { etapas[d.stage] = d; this.#emiteEtapa(d); }, stallMs: l.stallMs });
    let r;
    try {
      r = await cargaLandmarkers({
        visionUrl: this.#visionUrl, wasmUrl: this.#wasmUrl,
        faceModelUrl: this.#faceModelUrl, handModelUrl: this.#handModelUrl, poseModelUrl: this.#poseModelUrl,
        models: this.#models, delegate: this.#delegate,
        onGpuFallback: (err) => {
          caida = String(err?.message ?? err);
          this.#dispatch('error', { code: 'mediapipe-gpu-unavailable', message: caida });
        },
      }, l, tracker);
    } finally {
      tracker.dispose();
    }
    if (generacion !== this.#generacionInit) {
      cierraLandmarkers(r);
      throw new Error('Kodec: a newer init() replaced this one while it was loading its models');
    }
    if (l.signal?.aborted) {
      cierraLandmarkers(r);
      throw Object.assign(new Error('Kodec: the load was aborted'), { code: 'load-aborted', stage: 'face-model' });
    }
    this.#faceLandmarker = r.face;
    this.#handLandmarker = r.hand;
    this.#poseLandmarker = r.pose;
    this.#delegateUsed   = r.delegateUsed;
    this.#caraPreparada  = false;
    this.#ultimoTsMp     = 0;
    this.#caidaCara      = caida;
    this.#etapasCara     = etapas;
    this.#dispatch('delegate', this.#delegateUsed);
    this.#dispatch('status', 'ready');
  }

  #fallaCaptura(e, cause = null) {
    this.#dispatch('error', { code: 'capture-failed', message: String(e?.message ?? e), ...(cause ? { cause } : {}) });
    const h = this.stop();
    if (h) this.#asaAparcada = h;
  }

  #caraPerdida(porContexto = false) {
    const dropped = porContexto ? 0 : this.#dropSeguidos;
    const codigo = this.#recargasSesion > 0 && this.#codigoPerdida ? this.#codigoPerdida
      : porContexto && !this.#caraPreparada ? 'face-context-lost' : 'prepared-face-lost';
    const perdida = () => this.#fallaCaptura(new Error(porContexto ? 'the face model lost its GPU context'
      : `the face model rejected ${dropped} frames in a row`), codigo);
    if (this.#recargasSesion > 0) { perdida(); return; }
    const paradasAntes = this.#paradas;
    if (codigo === 'face-context-lost') {
      this.#dispatch('error', { code: codigo,
        message: 'the face model lost its GPU context (it would return no faces); reloading it once' });
    } else if (porContexto) {
      this.#dispatch('error', { code: codigo, cause: 'context-lost', dropped,
        message: 'the adopted face model lost its GPU context (it would return no faces); reloading it once' });
    } else {
      this.#dispatch('error', { code: codigo, dropped,
        message: `the adopted face model rejected its first ${dropped} frames; reloading it once` });
    }
    if (this.#paradas !== paradasAntes || !this.#running) return;
    const lim = this.#limitesArranque;
    if (lim?.signal?.aborted) { perdida(); return; }
    this.#recargasSesion = 1;
    this.#codigoPerdida = codigo;
    this.#recargando = true;
    cierraLandmarkers({ face: this.#faceLandmarker, hand: this.#handLandmarker, pose: this.#poseLandmarker });
    this.#faceLandmarker = null;
    this.#handLandmarker = null;
    this.#poseLandmarker = null;
    const corte = new AbortController();
    this.#corteRecarga = corte;
    const desenlaza = enlazaSenal(lim?.signal ?? null, corte);
    const paradas = this.#paradas;
    this.init({ ...(lim ?? {}), signal: corte.signal }).then(() => {
      if (this.#paradas !== paradas) return;
      this.#recargando = false;
      this.#corteRecarga = null;
      this.#dropSeguidos = 0;
      this.#procesadosDesdeCarga = 0;
      this.#baseTsSesion = null;
    }, (e) => {
      if (this.#paradas !== paradas) return;
      this.#recargando = false;
      this.#corteRecarga = null;
      this.#recargaFallo = true;
      perdida();
      void e;
    }).finally(desenlaza);
  }

  #emiteEtapa(d) {
    if (ETAPAS_VOZ.includes(d.stage)) this.#etapasVoz[d.stage] = d;
    this.#dispatch('load-stage', d);
  }

  get delegate() { return this.#delegateUsed; }

  get facePrepared() { return this.#caraPreparada; }

  get models() { return { ...this.#models }; }

  get version() { return VERSION; }

  #olvidaSesionAnterior() {
    this.#baseTsSesion = null;
    this.#dropSeguidos = 0;
    this.#procesadosDesdeCarga = 0;
    this.#recargasSesion = 0;
    this.#codigoPerdida = null;
    this.#recargando = false;
    this.#corteRecarga = null;
    this.#recargaFallo = false;
    this.#transcriptorCerrado = null;
    this.#tramosCerrados = [];
    this.#cutBy = null;
    this.#cutsTotal = 0;
    this.#cargaDeVoz = null;
    this.#arranqueDeTranscripcion = null;
    this.#latencias = [];
    this.#latenciasJuzgadas = 0;
    this.#latenciasExcedidas = 0;
    this.#latenciasFueraPorDescarte = 0;
    this.#latenciasTrasCorte = 0;
    this.#latenciasSinMagnitud = 0;
    this.#prevFaceBbox = null;
    this.#lastGamma    = { applied: false, gamma: 0 };
    this.#audioData    = _audioDataVacio();
  }

  async startOffline({ originEpochMs } = {}, limits) {
    if (this.#running || this.#arrancando) throw new Error('Kodec already running');
    this.#intentosDesdeParada++;
    this.#sueltaAsaAparcada();
    const limites = normalizeLoadLimits(limits);
    if (!Number.isFinite(originEpochMs)) {
      throw new TypeError('startOffline() requires originEpochMs: the epoch ms at which the recording started');
    }
    this.#arrancando = true;
    try {
      this.#olvidaSesionAnterior();
      this.#aprendidoAlArrancar = null;
      this.#wallClockOffset = Date.now() - performance.now();
      this.#audioProcessing = { agc: AQ_UNKNOWN, ns: AQ_UNKNOWN, ec: AQ_UNKNOWN, trust: 0 };
      this.#videoClockOffset   = null;
      this.#videoOffsetSamples = 0;
      this.#rvfcTsField        = null;
      this.#offscreen        ??= new OffscreenCanvas(1, 1);
      this.#correctionCanvas ??= new OffscreenCanvas(1, 1);
      if (!this.#faceLandmarker) {
        await this.#cargaCaraDelArranque({ ...limites, diferido: true });
      }
      this.#offline       = true;
      this.#origenEpochMs = originEpochMs;
      this.#ultimoPtsMs   = -Infinity;
      this.#captureMode   = 'offline';
      this.#running   = true;
      this.#sessionId = this.#externalSessionId ?? crypto.randomUUID();
      this.#seq       = 0;
      this.#audioSeq  = 0;
      if (!this.#skipWs) this.#connectWS();
      clearInterval(this.#timerCalidad);
      this.#timerCalidad = null;
      this.#retiraOyenteCalidad();
      this.#fpsVisibles = [];
      this.#fpsX100 = 0; this.#dropTotal = 0; this.#dropVentana = 0; this.#recortadosTotal = 0;
      this.#ventanaFpsCerrada = false;
      this.#dropParcial = 0; this.#tramasVentana = 0;
    } catch (e) {
      this.#devuelveHandle();
      throw e;
    } finally {
      this.#arrancando = false;
    }
  }

  async processFrame(frame, ptsMs) {
    if (!this.#offline || !this.#running) throw new Error('processFrame() requires startOffline()');
    if (!Number.isFinite(ptsMs) || ptsMs < 0) {
      throw new RangeError(`ptsMs must be a finite number >= 0, got ${ptsMs}`);
    }
    if (!(ptsMs > this.#ultimoPtsMs) || !_avanzaUnMicro(this.#ultimoTsMp, this.#marcaMp(ptsMs))) {
      throw new RangeError(`ptsMs must increase by at least 0.001 ms: got ${ptsMs} after ${this.#ultimoPtsMs}`);
    }
    const esVideoFrame = typeof frame?.displayWidth === 'number';
    if (esVideoFrame && ((frame.rotation ?? 0) !== 0 || frame.flip === true)) {
      throw new Error('processFrame() does not rotate: pass an upright frame '
                    + `(got rotation ${frame.rotation ?? 0}, flip ${frame.flip === true})`);
    }
    const w = esVideoFrame ? frame.displayWidth  : frame?.width;
    const h = esVideoFrame ? frame.displayHeight : frame?.height;
    if (!(w > 0 && h > 0)) {
      throw new TypeError('processFrame() needs a frame with dimensions (a closed VideoFrame has none)');
    }
    if (this.#enProcessFrame) {
      throw new Error('processFrame() is not reentrant: await the previous call instead of calling it '
                    + 'from inside an event listener');
    }
    this.#ultimoPtsMs = ptsMs;
    this.#salidaFrame = null;
    this.#enProcessFrame = true;
    try {
      this.#processFrame(frame, w, h, ptsMs, this.#origenEpochMs + ptsMs);
    } finally {
      this.#enProcessFrame = false;
    }
    const salida = this.#salidaFrame;
    this.#salidaFrame = null;
    return salida;
  }

  async start(stream, limits) {
    if (this.#running || this.#arrancando) throw new Error('Kodec already running');
    this.#intentosDesdeParada++;
    this.#limitesArranque = limits ?? null;
    this.#sueltaAsaAparcada();
    const limites = normalizeLoadLimits(limits);
    this.#arrancando = true;
    try {
      this.#olvidaSesionAnterior();
      this.#aprendidoAlArrancar = learnedState();
      this.#wallClockOffset = Date.now() - performance.now();
      this.#videoClockOffset = null;
      this.#videoOffsetSamples = 0;
      this.#rvfcTsField  = null;
      this.#audioProcessing = { agc: AQ_UNKNOWN, ns: AQ_UNKNOWN, ec: AQ_UNKNOWN, trust: 0 };
      this.#captureMode  = this.#resolveCaptureMode();
      if (!this.#captureMode) {
        throw new Error('Kodec requires OffscreenCanvas plus either MediaStreamTrackProcessor or '
                      + 'HTMLVideoElement.requestVideoFrameCallback. Use Chrome/Edge 94+, or Safari 16.4+ / iOS 16.4+.');
      }
      const pistaDeVideo = stream?.getVideoTracks?.()[0];
      if (!pistaDeVideo) {
        this.#dispatch('error', {
          code: 'no-video-track',
          message: 'the stream has no video track; Kodec cannot capture',
        });
        throw new Error('Kodec requires a stream with a video track');
      }
      if (pistaDeVideo.readyState === 'ended') {
        this.#dispatch('error', { code: 'track-ended', kind: 'video',
          message: 'the video track has already ended; open a new stream before start()' });
        throw new Error('Kodec: the video track has already ended (the stream was stopped or reused); '
                      + 'open a new stream with getUserMedia() before calling start()');
      }

      this.#pistaAbort = new AbortController();
      this.#vigilaPistas(stream);
      this.#offscreen        ??= new OffscreenCanvas(1, 1);
      this.#correctionCanvas ??= new OffscreenCanvas(1, 1);
      if (!this.#faceLandmarker) {
        await this.#cargaCaraDelArranque(limites);
      }
      this.#running   = true;
      this.#sessionId = this.#externalSessionId ?? crypto.randomUUID();
      this.#seq       = 0;
      this.#audioSeq  = 0;
      if (!this.#skipWs) this.#connectWS();
      this.#arrancaCalidadCaptura();
      this.#startStallWatchdog();
      this.#runVideoLoop(stream).catch((e) => {
        if (!this.#running) return;
        console.error('[Kodec] capture loop failed:', e);
        this.#fallaCaptura(e);
      });
      await this.#arrancaAudioConPlazo(stream);
    } catch (e) {
      this.#pistaAbort?.abort();
      this.#devuelveHandle();
      throw e;
    } finally {
      this.#arrancando = false;
    }
  }

  #siSeParoDuranteLaCarga(paradas) {
    if (this.#paradas === paradas) return;
    this.#faceLandmarker?.close();
    this.#handLandmarker?.close();
    this.#poseLandmarker?.close();
    this.#faceLandmarker = null;
    this.#handLandmarker = null;
    this.#poseLandmarker = null;
    this.#caraPreparada  = false;
    const err = new Error('Kodec was stopped while start() was loading its models');
    err.code = 'load-aborted';
    err.stage = 'face-model';
    throw err;
  }

  stop(opts) {
    const pedido = opts?.keepModels;
    const guarda = pedido === undefined ? this.#keepModels : !!pedido;
    const intentos = this.#intentosDesdeParada;
    this.#intentosDesdeParada = 0;
    const recogida = this.#asaAparcada;
    this.#asaAparcada = null;
    if (recogida && !guarda) recogida.release();
    const estabaEnMarcha = this.#running || this.#offline;
    const esperaAparcada = this.#esperandoVozDelHandle?.aparcada ? this.#esperandoVozDelHandle : null;
    if (esperaAparcada && !this.#vozAparcada) this.#vozAparcada = esperaAparcada.h;
    const asa = guarda && intentos > 0 ? this.#sacaLoQueSeConserva() : null;
    const conserva = (this.#keepUnadopted || guarda) && this.#running && !this.#offline;
    const enVivo = this.#running && !this.#offline;
    this.#paradas++;
    const espera = this.#esperandoVozDelHandle;
    this.#esperandoVozDelHandle = null;
    if (espera && (conserva || espera.aparcada)) { espera.desiste = true; espera.ctl.abort(); }
    this.#corteRecarga?.abort();
    this.#corteRecarga = null;
    const corte = this.#corteArranque;
    this.#corteArranque = null;
    if (corte) { corte.parada = true; corte.ctl.abort(); }
    const cortaAudio = this.#cortaEsperaAudio;
    this.#cortaEsperaAudio = null;
    cortaAudio?.();
    this.#running       = false;
    this.#offline       = false;
    this.#pistaAbort?.abort();
    const transcriptor  = this.#localTranscriber;
    this.#localTranscriber = null;
    if (transcriptor) this.#cierraTramo(transcriptor);
    this.#dejaDeJuzgar();
    try { transcriptor?.dispose?.(); } catch {   }
    const cargando = this.#transcriptorCargando;
    this.#transcriptorCargando = null;
    try { cargando?.dispose?.(); } catch {   }
    const drenando = this.#transcriptorDrenando;
    this.#transcriptorDrenando = null;
    try { drenando?.dispose?.(); } catch {   }
    const aparcada = this.#vozAparcada;
    this.#vozAparcada = null;
    aparcada?._liberaVoz(null, 'stopped');
    this.#vozVetada = false;
    this.#habilitando = null;
    this.#fichaHabilitando = null;
    this.#lastFrameTs = 0;
    this.#ultimoAvanceTs = 0;
    this.#nextDue     = 0;
    clearInterval(this.#audioAnchorTimer);
    this.#audioAnchorTimer = null;
    clearInterval(this.#timerCalidad);
    this.#timerCalidad = null;
    this.#retiraOyenteCalidad();
    this.#teardownVideoElement();
    this.#captureMode = null;
    this.#sessionId   = null;
    clearTimeout(this.#reconnectTimer);
    this.#reconnectTimer = null;
    this.#ws?.close(1000);
    this.#ws = null;
    this.#audioTrack = null;
    if (this.#audioWorklet) {
      this.#audioWorklet.port.onmessage = null;
      this.#audioWorklet.disconnect();
      this.#audioWorklet = null;
    }
    this.#audioCtx?.close();
    this.#audioCtx = null;
    this.#faceLandmarker?.close();
    this.#handLandmarker?.close();
    this.#poseLandmarker?.close();
    this.#faceLandmarker = null;
    this.#handLandmarker = null;
    this.#poseLandmarker = null;
    this.#caraPreparada  = false;
    const h = this.#prepared;
    const cargas = asa ? [...asa.cargas] : [];
    const soltadas = [];
    if (estabaEnMarcha && h && (h._dueno === null || h._dueno === this)) {
      if (asa && enVivo) {
        for (const [nombre, enUso] of   ([['_cara', asa.h._cara.pedida], ['_voz', asa.h._voz.pedida]])) {
          const p = h[nombre];
          if (p.estado !== 'loading' && p.estado !== 'done') continue;
          const libera = (  publico) => {
            soltadas.push({ part: nombre === '_cara' ? 'face' : 'speech', reason: publico });
            return nombre === '_cara' ? h._liberaCara(null, 'stopped', publico) : h._liberaVoz(null, 'stopped', publico);
          };
          if (enUso) libera('superseded');
          else if (nombre === '_voz' && Kodec.keepHeldBack().speech !== null) libera('webkit');
          else cargas.push(absorbeParte(h, asa.h, nombre));
        }
        if (h._dueno === this) h._dueno = null;
      } else if (conserva) {
        if (Kodec.keepHeldBack().speech !== null) h._liberaVoz(null, 'stopped');
        if (h._dueno === this) h._dueno = null;
      } else {
        if (asa) {
          for (const [nombre, part] of   ([['_cara', 'face'], ['_voz', 'speech']])) {
            const e = h[nombre].estado;
            if (e !== 'loading' && e !== 'done') continue;
            soltadas.push({ part, reason: 'offline' });
            if (nombre === '_cara') h._liberaCara(null, 'stopped', 'offline'); else h._liberaVoz(null, 'stopped', 'offline');
          }
        }
        h._liberaRestante('stopped');
      }
    }
    let devuelta = recogida && guarda ? recogida : null;
    if (asa) {
      asientaAsa(asa.h, cargas);
      const kept = [asa.h._cara, asa.h._voz].some((p) => p.estado === 'done' || p.estado === 'loading');
      if (kept) devuelta = asa.h;
      this.#dispatch('keep-result', { kept, parts: asa.h.parts, released: soltadas });
    }
    this.#dispatch('status', 'stopped');
    return devuelta;
  }

  #sueltaAsaAparcada() {
    const h = this.#asaAparcada;
    this.#asaAparcada = null;
    if (!h) return;
    h._liberaCara(null, 'stopped', 'superseded');
    h._liberaVoz(null, 'stopped', 'superseded');
    h._liberado = true;
  }

  #sacaLoQueSeConserva() {
    const h = new KodecPrepared(PREPARADO_INTERNO);
    const c = h._cara;
    if (!this.#running && !this.#offline) {
      for (const p of [h._cara, h._voz]) { p.pedida = true; p.estado = 'none'; p.reason = 'not-running'; p.origen = null; }
      return { h, cargas: [] };
    }
    if (this.#recargando || (!this.#faceLandmarker && this.#recargaFallo)) {
      Object.assign(c, { pedida: true, origen: 'stop', estado: 'released',
                         reason: this.#recargando ? 'stopped' : 'load-failed' });
    } else if (this.#faceLandmarker && !this.#offline && this.#dropSeguidos >= Kodec._caidasCaraPerdida) {
      Object.assign(c, { pedida: true, origen: 'stop', estado: 'released', reason: 'frames-dropped' });
    } else if (this.#faceLandmarker && CARAS_SIN_CONTEXTO.has(this.#faceLandmarker)) {
      Object.assign(c, { pedida: true, origen: 'stop', estado: 'released', reason: 'context-lost' });
    } else if (this.#faceLandmarker) {
      c.pedida = true;
      c.origen = 'stop';
      if (this.#offline) {
        c.estado = 'released';
        c.reason = 'offline';
      } else {
        c.cfg = Kodec.#configVision(this);
        c.valor = { face: this.#faceLandmarker, hand: this.#handLandmarker, pose: this.#poseLandmarker,
                    delegateUsed: this.#delegateUsed, caida: this.#caidaCara, ultimoTsMp: this.#ultimoTsMp,
                    etapas: { ...this.#etapasCara } };
        c.estado = 'done';
        Object.assign(h._etapas, this.#etapasCara);
        this.#faceLandmarker = null;
        this.#handLandmarker = null;
        this.#poseLandmarker = null;
      }
    }
    const cargas = [];
    const t = this.#localTranscriber;
    const aparcada = this.#vozAparcada;
    if (!t && aparcada && aparcada._voz.estado === 'failed') {
      Object.assign(h._voz, { pedida: true, origen: 'stop', estado: 'failed', reason: aparcada._voz.reason });
    } else if (!t && this.#transcriptorDrenando) {
      Object.assign(h._voz, { pedida: true, origen: 'stop', estado: 'released', reason: 'stopped' });
    } else if (!t && aparcada && (aparcada._voz.estado === 'loading' || aparcada._voz.estado === 'done')) {
      this.#vozAparcada = null;
      const pv = aparcada._voz;
      h._voz = pv;
      pv.casa = h;
      h.transcription = aparcada.transcription;
      Object.assign(h._etapas, aparcada._etapasDe('voz'));
      if (pv.estado === 'loading' && pv.promesa) cargas.push(pv.promesa);
    } else if (!t && !this.#transcriptorCargando && this.#vozVetada) {
      Object.assign(h._voz, { pedida: true, origen: 'stop', estado: 'released', reason: 'refused' });
    } else if (t || this.#transcriptorCargando) {
      const v = h._voz;
      v.pedida = true;
      v.origen = 'stop';
      v.cfg = this.#cfgVoz;
      const noSeConserva = (  estado,   reason) => { v.estado = estado; v.reason = reason; };
      if (!t) noSeConserva('released', 'load-in-flight');
      else if (this.#offline) noSeConserva('released', 'offline');
      else if (Kodec.keepHeldBack().speech !== null) noSeConserva('released', 'webkit');
      else if (t._motorMuerto()) noSeConserva('failed', 'engine-died');
      else if (t._ultimaFallo) noSeConserva('failed', 'engine-failing');
      else {
        this.#localTranscriber = null;
        this.#cierraTramo(t);
        h.transcription = this.#transcripcionVoz;
        Object.assign(h._etapas, this.#etapasVoz);
        cargas.push(cedeVoz(v, t, Kodec._topeQuietudMs));
      }
    }
    return { h, cargas };
  }

  static prepare(opts = {}) {
    const o = opts ?? {};
    const level = o.level ?? 'memory';
    if (level !== 'memory' && level !== 'cache') {
      throw new TypeError("Kodec.prepare(): level must be 'memory' or 'cache'");
    }
    const face = o.face === undefined ? true : o.face;
    const speech = o.speech ?? false;
    const limCara = normalizeLoadLimits(face && typeof face === 'object'
      ? { timeoutMs: face.timeoutMs, stallMs: face.stallMs } : {});
    const limVoz = normalizeLoadLimits(speech && typeof speech === 'object'
      ? { timeoutMs: speech.timeoutMs, stallMs: speech.stallMs } : {});
    if (o.signal != null && typeof o.signal.aborted !== 'boolean') {
      throw new TypeError('Kodec.prepare(): signal must be an AbortSignal');
    }
    const h = new KodecPrepared(PREPARADO_INTERNO);
    h._onStage = typeof o.onStage === 'function' ? o.onStage : null;
    const k = new Kodec('', { ...(o.vision ?? {}), skipWs: true });
    const partes = [];
    if (face !== false) partes.push(Kodec.#preparaCara(h, k, limCara, o.signal ?? null, level));
    if (speech) partes.push(Kodec.#preparaVoz(h, speech, limVoz, o.signal ?? null, level, { ...k.#models }));
    asientaAsa(h, partes);
    return h;
  }

  static #configVision(k) {
    return { delegate: k.#delegate, models: k.#models, visionUrl: k.#visionUrl, wasmUrl: k.#wasmUrl,
             faceModel: k.#faceModelUrl, handModel: k.#handModelUrl, poseModel: k.#poseModelUrl };
  }

  static #preparaCara(h, k, lim, externa, level) {
    const c = h._cara;
    c.pedida = true;
    c.estado = 'loading';
    c.cfg = Kodec.#configVision(k);
    c.corte = new AbortController();
    const desenlaza = enlazaSenal(externa, c.corte);
    k.addEventListener('load-stage', (e) => c.casa._anota(  (e).detail));
    let caida = null;
    k.addEventListener('error', (e) => {
      const d =   (e).detail;
      if (d?.code === 'mediapipe-gpu-unavailable') caida = d.message ?? '';
    });
    c.promesa = (async () => {
      const limites = { signal: c.corte.signal, timeoutMs: lim.timeoutMs, stallMs: lim.stallMs };
      try {
        if (level === 'cache') {
          const r = await precargaCara({ visionUrl: k.#visionUrl, wasmUrl: k.#wasmUrl, faceModelUrl: k.#faceModelUrl,
            handModelUrl: k.#handModelUrl, poseModelUrl: k.#poseModelUrl, models: k.#models },
            limites, (d) => c.casa._anota(d));
          if (c.estado === 'loading') {
            c.estado = r === 'done' ? 'cached' : 'failed';
            if (r !== 'done') c.reason = razonDeEtapas(c.casa._etapasDe('cara'));
          }
          return;
        }
        await k.init(limites);
        const r = { face: k.#faceLandmarker, hand: k.#handLandmarker, pose: k.#poseLandmarker,
                    delegateUsed: k.#delegateUsed, caida };
        k.#faceLandmarker = null;
        k.#handLandmarker = null;
        k.#poseLandmarker = null;
        if (c.estado !== 'loading') { cierraLandmarkers(r); return; }
        c.valor = { ...r, ultimoTsMp: 0, etapas: c.casa._etapasDe('cara') };
        c.estado = 'done';
      } catch (e) {
        if (c.estado === 'loading') { c.estado = 'failed'; c.reason = razonDeFallo(e); }
      } finally {
        if (c.estado === 'released' || c.estado === 'failed') c.casa._cierraAbiertas(ETAPAS_CARA);
      }
    })().finally(desenlaza);
    return c.promesa;
  }

  static #preparaVoz(h, opc, lim, externa, level, models) {
    const v = h._voz;
    v.pedida = true;
    v.estado = 'loading';
    v.cfg = opcionesDeCargaDeVoz(opc);
    v.corte = new AbortController();
    const desenlaza = enlazaSenal(externa, v.corte);
    const vacia = { ms: null, bytes: null, total: null, source: 'unknown' };
    v.promesa = (async () => {
      const t0 = performance.now();
      const quedan = () => (lim.timeoutMs === null ? null
        : Math.max(1, lim.timeoutMs - (performance.now() - t0)));
      try {
        const puerta = await withLoadLimits(canTranscribe({ device: opc.device ?? null, model: opc.model, models,
          allowWasmWorker: !!opc.allowWasmWorker, wasmPaths: opc.wasmPaths ?? null,
          fps: null, dtype: opc.dtype ?? null }), { signal: v.corte.signal, timeoutMs: lim.timeoutMs,
          onAbandon: (code) => {
            v.casa._anota({ stage: 'stt-library', status: 'failed', reason: code === 'load-timeout' ? 'timeout' : 'aborted',
                       ...vacia });
          } });
        const wasmPathsVoz = opc.wasmPaths ?? null;
        const provisional = !puerta.possible && puerta.executorAfterVeto != null;
        const ejecutor = provisional ? puerta.executorAfterVeto : (puerta.effectiveExecutor ?? null);
        v.casa.transcription = { possible: puerta.possible, pending: provisional ? 'provisional-video-veto' : null,
          blocker: puerta.blocker ?? null, effectiveExecutor: ejecutor,
          artifactItWouldUse: provisional ? expectedArtifact(ejecutor, wasmPathsVoz) : (puerta.artifactItWouldUse ?? null),
          message: puerta.message ?? null };
        if (!puerta.possible && !provisional) {
          for (const st of ETAPAS_VOZ) v.casa._anota({ stage: st, status: 'skipped', blocker: puerta.blocker, ...vacia });
          if (v.estado === 'loading') { v.estado = 'skipped'; v.reason = 'refused'; }
          return;
        }
        if (v.estado !== 'loading') return;
        if (provisional) v.casa._anota({ stage: 'stt-library', status: 'pending', pending: 'provisional-video-veto', ...vacia });
        const limites = { signal: v.corte.signal, timeoutMs: quedan(), stallMs: lim.stallMs };
        if (level === 'cache') {
          const r = await precargaVoz(opc, { executor: ejecutor, limits: limites,
                                             emit: (d) => v.casa._anota(d) });
          if (v.estado === 'loading') {
            v.estado = r === 'done' ? 'cached' : r;
            if (r !== 'done') v.reason = r === 'skipped' ? 'not-supported' : razonDeEtapas(v.casa._etapasDe('voz'));
          }
          return;
        }
        const t = new KodecTranscriber({ ...v.cfg, ...opcionesDeEjecucionDeVoz(opc), modelosMediaPipe: models,
                                         allowWasmWorker: !!puerta.riskAccepted || (provisional && !!opc.allowWasmWorker),
                                         onStage: (d) => v.casa._anota(d), limits: limites });
        v.t = t;
        const cargado = await t.init();
        if (v.estado !== 'loading') { try { t.dispose(); } catch {   } return; }
        if (cargado === false) { try { t.dispose(); } catch {   } v.estado = 'skipped'; v.reason = 'not-supported'; return; }
        v.valor = t;
        v.estado = 'done';
      } catch (e) {
        if (v.estado === 'loading') { v.estado = 'failed'; v.reason = razonDeFallo(e); }
      } finally {
        v.t = null;
        if (v.estado === 'released' || v.estado === 'failed') v.casa._cierraAbiertas(ETAPAS_VOZ);
      }
    })().finally(desenlaza);
    return v.promesa;
  }

  #reclamaHandle() {
    const h = this.#prepared;
    if (!h) return null;
    if (h._dueno && h._dueno !== this) {
      this.#prepared = null;
      this.#dispatch('error', { code: 'prepared-already-adopted',
        message: 'this prepared handle was already adopted by another Kodec instance; loading normally' });
      return null;
    }
    h._dueno = this;
    return h;
  }

  #devuelveHandle() {
    const h = this.#prepared;
    if (h && h._dueno === this && !this.#running && !this.#offline) h._dueno = null;
  }

  async #cargaCaraDelArranque(limites) {
    const paradas = this.#paradas;
    const corte = { ctl: new AbortController(), parada: false };
    const desenlaza = enlazaSenal(limites.signal, corte.ctl);
    this.#corteArranque = corte;
    try {
      await this.#adoptaOCargaCara({ ...limites, signal: corte.ctl.signal,
        motivo: (  code) => (corte.parada ? 'stopped' : code === 'load-timeout' ? 'timeout' : 'aborted') });
    } catch (e) {
      try { this.#siSeParoDuranteLaCarga(paradas); } catch (parada) {
        if (  (e)?.subStage)   (parada).subStage =   (e).subStage;
        throw parada;
      }
      throw e;
    } finally {
      desenlaza();
      if (this.#corteArranque === corte) this.#corteArranque = null;
    }
    this.#siSeParoDuranteLaCarga(paradas);
  }

  async #adoptaOCargaCara(limites) {
    const t0 = performance.now();
    if (await this.#adoptaCara(limites)) return;
    const quedan = limites.timeoutMs === null ? null
      : Math.max(1, limites.timeoutMs - (performance.now() - t0));
    await this.init({ ...limites, timeoutMs: quedan });
  }

  async #adoptaCara(limites) {
    const h = this.#reclamaHandle();
    if (!h || !h._cara.pedida) return false;
    if (  (limites).diferido && h._cara.origen === 'stop'
        && (h._cara.estado === 'loading' || h._cara.estado === 'done')) {
      h._liberaCara(null, null, 'offline');
      return false;
    }
    if (h._cara.estado === 'loading' || h._cara.estado === 'done') {
      const mia = Kodec.#configVision(this);
      const campos = Object.keys(mia).filter((c) => JSON.stringify(mia[c]) !== JSON.stringify(h._cara.cfg[c]));
      if (campos.length) {
        h._liberaCara(null, 'stale');
        this.#dispatch('error', { code: 'prepared-stale', fields: campos,
          message: 'the prepared face models were loaded with different options (' + campos.join(', ')
            + '); they are released and the requested ones are loaded' });
        return false;
      }
    }
    const r = await h._toma('cara', limites);
    if (!r) return false;
    this.#faceLandmarker = r.face;
    this.#handLandmarker = r.hand;
    this.#poseLandmarker = r.pose;
    this.#delegateUsed   = r.delegateUsed;
    this.#caraPreparada  = true;
    this.#ultimoTsMp     = r.ultimoTsMp ?? 0;
    this.#caidaCara      = r.caida ?? null;
    this.#etapasCara     = { ...(r.etapas ?? {}) };
    if (r.caida !== null) this.#dispatch('error', { code: 'mediapipe-gpu-unavailable', message: r.caida });
    this.#dispatch('delegate', this.#delegateUsed);
    this.#dispatch('status', 'ready');
    return true;
  }

  static speechPrefetchHeldBack() { return prefetchRetenidoPor(); }

  static keepHeldBack() { return { speech: esWebKit() === true ? 'webkit' : null }; }

  static async cacheStatus(opts = {}) {
    const r = { speechWeights: 'unknown', sttRuntime: 'unknown', faceModel: 'unknown',
                sttLibrary: 'unknown', visionRuntime: 'unknown' };
    const o = opts ?? {};
    const cs = globalThis.caches;
    if (!cs || typeof cs.open !== 'function') return r;
    if (o.transformers || (o.transformersUrl && o.transformersUrl !== TRANSFORMERS_URL)) return r;
    let cache;
    try { cache = await cs.open(TF420.cacheKey); } catch { return r; }
    const mira = async (claves) => {
      try {
        for (const k of claves) if (!(await cache.match(k))) return 'not-cached';
        return 'cached';
      } catch { return 'unknown'; }
    };
    const escalon = ESCALERA[0];
    const model = o.model ?? escalon.model;
    const dtype = o.dtype ?? (o.model ? null : escalon.dtype);
    const ficheros = dtype ? LADDER_FILES[model + '|' + dtype] : null;
    if (ficheros) {
      r.speechWeights = await mira(cacheKeysFor({ remoteHost: o.modelHost ? _urlAbsoluta(o.modelHost) : TF420.remoteHost,
        remotePathTemplate: TF420.remotePathTemplate, model, revision: revisionFor(model, o.modelHost), files: ficheros }));
    }
    const dispositivo = o.device ??   (escalon.device);
    const rutas = o.wasmPaths ? wasmPathsParaEsteMotor(o.wasmPaths, dispositivo).rutas : runtimeForDevice(dispositivo);
    if (rutas && typeof rutas === 'object' && rutas.wasm) r.sttRuntime = await mira([_urlAbsoluta(rutas.wasm)]);
    return r;
  }

  static #measureCtxAnchor(ctx) {
    const ot = ctx?.getOutputTimestamp?.();
    if (!ot || ot.contextTime === undefined) return null;
    const perfAtCtx0 = ot.performanceTime - ot.contextTime * 1000;
    return performance.timeOrigin + perfAtCtx0;
  }

  enableLocalTranscription(opts = {}) {
    if (this.#habilitando) return this.#habilitando;
    const ficha = { cancelada: false };
    this.#fichaHabilitando = ficha;
    const p = this.#habilitaTranscripcion(opts)
      .finally(() => {
        if (this.#habilitando === p) this.#habilitando = null;
        if (this.#fichaHabilitando === ficha) this.#fichaHabilitando = null;
      });
    this.#habilitando = p;
    return p;
  }

  async #habilitaTranscripcion({ model, dtype, language, diarization = false,
                                   transformers = null, transformersUrl = null,
                                   modelHost = null, wasmPaths = null, device = null,
                                   proxy = false, vad = {}, transcriberUrl = undefined,
                                   minAvgLogprob = -1.0, sileroVad = false,
                                   repetitionLoop = true,
                                   allowWasmWorker = false,
                                   progress = false,
                                   signal = null, timeoutMs = null, stallMs = null } = {}) {
    const limites = normalizeLoadLimits({ signal, timeoutMs, stallMs });
    const ficha = this.#fichaHabilitando ?? { cancelada: false };
    if (!this.#running)         throw new Error('Kodec is not running');
    if (this.#offline) {
      throw new Error('enableLocalTranscription: not available after startOffline() — '
                    + 'an offline session has no audio');
    }
    if (this.#localTranscriber) return true;
    if (!this.#audioWorklet) {
      const message = this.#audioStartError
        ? `enableLocalTranscription: audio failed to start (${this.#audioStartError}), so there is `
        + 'nothing to transcribe. '
        + ((/blob:/i.test(this.#audioStartError)
            && /(content )?security policy|blocked|denied/i.test(this.#audioStartError))
          ? 'That is a Content-Security-Policy: the AudioWorklet is governed by script-src and needs '
            + 'blob: there. '
          : 'If the page sends a Content-Security-Policy, check that script-src allows blob:. ')
        + 'The "error" event with code "audio-start-failed" carries the same cause.'
        : this.#audioTrack
        ? 'enableLocalTranscription: audio has not finished starting up (there is no worklet yet '
        + '— for example a resume() hung on iOS), so there is nothing to transcribe yet. Wait for '
        + 'the "audio-suspended" event, or for #startAudio() to finish, before calling.'
        : 'enableLocalTranscription: the stream has no audio track, '
        + 'so there is nothing to transcribe. Pass it a stream with audio.';
      throw new Error(message);
    }
    if (transcriberUrl !== undefined) {
      console.warn('[kodec] transcriberUrl is deprecated and ignored: the transcriber ships inside '
                 + 'kodec.js since 2.1. Use transformersUrl/modelHost if you need to control where '
                 + 'the library or the weights come from.');
    }
    const sesion = this.#sessionId;
    const paradasAlEntrar = this.#paradas;
    const otraSesion = () => this.#sessionId !== sesion || this.#paradas !== paradasAlEntrar;
    const t0 = performance.now();
    const fin = limites.timeoutMs === null ? null : t0 + limites.timeoutMs;
    const quedan = () => (fin === null ? null : Math.max(1, fin - performance.now()));
    this.#cargaDeVoz = null;
    const cierraCarga = (outcome, stage = null, reason = null) => {
      if (otraSesion()) return;
      this.#cargaDeVoz = { outcome, stage, reason, ms: Math.round(performance.now() - t0) };
    };
    const previas = makeStageTracker({ emit: (d) => this.#emiteEtapa(d), stallMs: null });
    const conLimite = (promesa) => withLoadLimits(promesa, { signal: limites.signal, timeoutMs: quedan(),
      onAbandon: (code) => previas.fail('stt-library', code === 'load-timeout' ? 'timeout' : 'aborted') });
    const vencida = (e) => e?.code === 'load-timeout' || e?.code === 'load-aborted';
    let puerta, fpsPuerta;
    try {
      await conLimite(this.#esperaVentanaQueCaduque(
        () => previas.set('stt-library', 'pending', { pending: 'provisional-video-veto' })));
      if (!this.#running || otraSesion() || !this.#audioWorklet) {
        throw new Error('Kodec is not running');
      }
      if (ficha.cancelada) return false;
      if (this.#localTranscriber) return true;
      fpsPuerta = this.captureQuality.fps ?? null;
      puerta = await conLimite(canTranscribe({ device, model, models: this.#models,
                                                allowWasmWorker, wasmPaths,
                                                fps: fpsPuerta,
                                                dtype }));
    } catch (e) {
      if (!vencida(e)) throw e;
      cierraCarga('failed', 'stt-library', e.code === 'load-timeout' ? 'timeout' : 'aborted');
      return false;
    } finally {
      previas.dispose();
    }
    if (!this.#running || otraSesion() || !this.#audioWorklet) {
      throw new Error('Kodec is not running');
    }
    if (ficha.cancelada) return false;
    if (!puerta.possible) {
      if (this.#prepared && (this.#prepared._dueno ?? this) === this) this.#prepared._liberaVoz(null, 'refused');
      if (this.#vozAparcada) { this.#vozAparcada._liberaVoz(null, 'refused'); this.#vozAparcada = null; }
      for (const st of ETAPAS_VOZ) this.#emiteEtapa({ stage: st, status: 'skipped', blocker: puerta.blocker,
                                                      ms: null, bytes: null, total: null, source: 'unknown' });
      cierraCarga('skipped');
      console.warn(`[kodec] transcription not enabled — ${puerta.message}`);
      this.#anotaCorte({ reason: puerta.blocker, when: 'at-the-gate', executor: puerta.executor });
      this.#dispatch('transcription-refused',
        { reason: puerta.blocker, executor: puerta.executor, message: puerta.message,
          rung: puerta.rung });
      return false;
    }
    if (puerta.riskAccepted) {
      console.warn(`[kodec] allowWasmWorker: transcribing without WebGPU. ${puerta.message}`);
    }
    if (puerta.explicit && device && device !== 'webgpu') {
      console.warn(`[kodec] explicit device:"${device}": the inference will block the main thread `
        + 'and video capture WILL STOP for its whole duration — roughly 5 to 18 s per utterance '
        + 'on phones, with whisper-base/q4. The pulse needs 10 s '
        + 'in a row at 8 fps or more, so it will break around every utterance.');
    }
    let adoptado = null;
    const aparcada = this.#vozAparcada;
    this.#vozAparcada = null;
    const h = aparcada ?? this.#reclamaHandle();
    if (h && h._voz.pedida && (h._voz.estado === 'loading' || h._voz.estado === 'done')) {
      const campos = camposDistintos(opcionesDeCargaDeVoz({ model, dtype, device, wasmPaths, transformersUrl,
        transformers, modelHost, sileroVad, proxy, allowWasmWorker }), h._voz.cfg);
      if (campos.length) {
        h._liberaVoz(null, 'stale');
        this.#dispatch('error', { code: 'prepared-stale', fields: campos,
          message: 'the prepared speech model was loaded with different options (' + campos.join(', ')
            + '); it is released and the requested one is loaded' });
      } else {
        const espera = { h, ctl: new AbortController(), desiste: false, aparcada: h === aparcada };
        const desenlaza = enlazaSenal(limites.signal, espera.ctl);
        this.#esperandoVozDelHandle = espera;
        const asentandose = h._voz.origen === 'stop' && h._voz.estado === 'loading';
        const tAsiento = performance.now();
        const etapaAsiento = (  status, extra = {}) => this.#emiteEtapa({ stage: 'stt-session',
          status, ...extra, ms: status === 'pending' ? null : Math.round(performance.now() - tAsiento),
          bytes: null, total: null, source: 'unknown' });
        if (asentandose) etapaAsiento('pending', { pending: 'another-load' });
        try {
          adoptado = await h._toma('voz', { signal: espera.ctl.signal, timeoutMs: quedan(),
                                            vigente: () => !espera.desiste && this.#paradas === paradasAlEntrar });
        } catch (e) {
          if (espera.desiste) {
            if (this.#running && !otraSesion() && ficha.cancelada) return false;
            throw new Error('Kodec is not running');
          }
          if (!vencida(e)) throw e;
          cierraCarga('failed',   (e).stage ?? 'stt-library',
                        (e).code === 'load-timeout' ? 'timeout' : 'aborted');
          return false;
        } finally {
          desenlaza();
          if (this.#esperandoVozDelHandle === espera) this.#esperandoVozDelHandle = null;
        }
        if (adoptado) adoptado._onMuerte = null;
        if (asentandose && this.#running && !otraSesion()) etapaAsiento(adoptado ? 'done' : 'failed', adoptado ? {} : { reason: 'error' });
        if (!this.#running || otraSesion() || !this.#audioWorklet) {
          try { adoptado?.dispose(); } catch {   }
          throw new Error('Kodec is not running');
        }
        if (ficha.cancelada) {
          try { adoptado?.dispose(); } catch {   }
          return false;
        }
      }
    }
    const onTranscript = ({ text, lang, final, speaker, utteranceSeq, startMs, endMs, spokenMs,
                     avgLogprob, silero, latencyMs, closedBy, retried }) => {
      const msg = {
        type: 'transcript',
        seq:  this.#audioSeq++,
        utteranceId: `${this.#sessionId}:${utteranceSeq}`,
        t:    (performance.now() + this.#wallClockOffset) / 1000,
        text, lang, final, speaker,
        startMs, endMs, spokenMs,
        avgLogprob,
        silero,
        latencyMs, closedBy,
        retried,
      };
      if (this.#wsAbierto) this.#ws.send(JSON.stringify(msg));
      this.#dispatch('transcript', msg);
    };
    const t = adoptado ?? new KodecTranscriber({
      model, dtype, language, diarization, vad,
      minAvgLogprob, sileroVad, repetitionLoop,
      modelosMediaPipe: { ...this.#models },
      transformers, transformersUrl, modelHost, wasmPaths,
      device, proxy,
      allowWasmWorker: !!puerta.riskAccepted,
      onProgress: progress ? ((d) => this.#dispatch('model-progress', d)) : null,
      onStage: (d) => this.#emiteEtapa(d),
      limits: { signal: limites.signal, timeoutMs: quedan(), stallMs: limites.stallMs },
      onTranscript,
    });
    if (adoptado) adoptado._reaplicaEjecucion({ language, vad, minAvgLogprob, repetitionLoop, diarization, onTranscript });
    const baseAntesDeCargar = this.#fpsBase();
    this.#transcriptorCargando = t;
    let listo;
    try {
      if (adoptado) listo = true;
      else listo = await t.init();
    } catch (e) {
      if (vencida(e)) {
        cierraCarga('failed',   (e).stage ?? null,
                      (e).code === 'load-timeout' ? 'timeout' : 'aborted');
        return false;
      }
      if (!(  (e)?.porCierre)) {
        if (  (e)?.code === 'stt-runtime-missing') cierraCarga('failed', 'stt-runtime', 'network');
        else if (  (e)?.reason === 'integrity') cierraCarga('failed', 'stt-weights', 'integrity');
        else if (  (e)?.code === 'wasm-needs-worker') {
          cierraCarga('failed', 'stt-session', 'needs-worker');
          console.warn('[kodec] ' +   (e).message);
          this.#dispatch('error', { code: 'wasm-needs-worker', message: String(  (e).message),
            workerFailedBecause: t.workerFailedBecause ?? null, workerBlockedByCsp: !!t.workerBlockedByCsp });
          return false;
        }
        else cierraCarga('failed', null, 'error');
      }
      if (  (e)?.porCierre) {
        if (this.#running && !otraSesion() && ficha.cancelada) return false;
        throw new Error('Kodec is not running');
      }
      throw e;
    } finally {
      if (this.#transcriptorCargando === t) this.#transcriptorCargando = null;
    }
    if (!this.#running || otraSesion() || !this.#audioWorklet) {
      try { t.dispose(); } catch {   }
      throw new Error('Kodec is not running');
    }
    if (ficha.cancelada) {
      try { t.dispose(); } catch {   }
      return false;
    }
    if (listo === false) { cierraCarga('skipped'); return false; }
    cierraCarga('done');
    if (aparcada && !adoptado) aparcada._liberaVoz(null, 'stale');
    this.#vozVetada = false;
    this.#cfgVoz = adoptado && h ? h._voz.cfg ?? null : opcionesDeCargaDeVoz({ model, dtype, device, wasmPaths,
      transformersUrl, transformers, modelHost, sileroVad, proxy, allowWasmWorker });
    this.#transcripcionVoz = { possible: true, pending: null, blocker: null,
      effectiveExecutor: puerta?.effectiveExecutor ?? null, artifactItWouldUse: puerta?.artifactItWouldUse ?? null,
      message: puerta?.message ?? null };
    this.#audioAnchor = Kodec.#measureCtxAnchor(this.#audioCtx);
    clearInterval(this.#audioAnchorTimer);
    this.#audioAnchorTimer = setInterval(() => {
      const a = Kodec.#measureCtxAnchor(this.#audioCtx);
      if (a !== null) this.#audioAnchor = a;
    }, 10000);
    this.#audioAnchorTimer?.unref?.();
    const sr = this.#audioCtx.sampleRate;
    t.setSampleClock((sample) => (this.#audioAnchor === null ? null : this.#audioAnchor + (sample / sr) * 1000));
    t._onError = (err) => this.#dispatch('error', { code: 'transcribe-failed', message: String(err?.message ?? err) });
    t._onDiscarded = (d) => this.#dispatch('transcript-discarded', d);
    t._onDiscardedVad = (info) => this._emiteDescarteDeVad(info);
    this._ponEnMarchaLosGuardianes(t);
    t._onNoClock = () => this.#dispatch('error', { code: 'transcript-no-clock',
      message: 'transcript with no startMs/endMs: the audio clock anchor is unavailable. The text '
             + 'is valid; the timestamps are null and must not be used in arithmetic.' });
    this.#transcripcionDesde = performance.now();
    this.#fpsAlHabilitar = baseAntesDeCargar ?? this.#fpsBase();
    const vetoRetirado = retiraVetoProvisionalCaducado(fpsPuerta);
    this.#costeAcumuladoMs = 0;
    this.#laTranscripcionArranco(t);
    this.#audioWorklet?.port.postMessage({ rawBuf: true });
    this.#arranqueDeTranscripcion = {
      backend: t.device, model: t.model, diarization: !!diarization,
      language: t.language, languageSource: t.languageSource,
      dtype: t.dtype, modelReason: t.modelReason,
      deviceFellBackFrom: t.deviceFellBackFrom,
      artifact: t.artifact ?? null,
      sileroReady: t.sileroReady,
      usesWorker: t.usesWorker,
      provisionalVetoLifted: vetoRetirado,
    };
    this.#dispatch('local-transcription-enabled', { ...this.#arranqueDeTranscripcion });
    return true;
  }

  pauseLocalTranscription()  { this.#localTranscriber?.pause(); }
  resumeLocalTranscription() { this.#localTranscriber?.resume(); }

  async flushLocalTranscription(opts = {}) { return this.#localTranscriber?.flush(opts); }

  takeTranscriptDelta() { return this.#localTranscriber?.takeDelta() ?? null; }

    _inyectaTranscriptorParaPruebas(t) { this.#localTranscriber = t; }
    _limpiaTranscriptorCerradoParaPruebas() { this.#transcriptorCerrado = null; this.#tramosCerrados = []; }
    _dejaDeJuzgarParaPruebas() { this.#dejaDeJuzgar(); }
    _arrancoLaTranscripcionParaPruebas(t) { this.#laTranscripcionArranco(t); }
    _cierraVentanaParaPruebas(fps, { hidden = false } = {}) {
    this.#ventanaOculta = hidden;
    this.#cierraVentanaCalidad(fps);
  }
    _fpsBaseParaPruebas() { return this.#fpsBase(); }
    get _fpsAlHabilitarParaPruebas() { return this.#fpsAlHabilitar; }
    _fallaCapturaParaPruebas(e) { this.#fallaCaptura(e); }
    get _asaAparcadaParaPruebas() { return this.#asaAparcada; }
    get _transcriptorParaPruebas() { return this.#localTranscriber ?? this.#transcriptorCerrado; }
    _finjeSesionParaPruebas() {
    this.#running = true;
    this.#intentosDesdeParada++;
    this.#sessionId = this.#externalSessionId ?? crypto.randomUUID();
    this.#audioWorklet = { port: { postMessage() {} }, disconnect() {} };
    this.#audioCtx = {
      sampleRate: 48000,
      getOutputTimestamp: () => ({ contextTime: 0, performanceTime: performance.now() }),
      close() {},
    };
  }

  _emiteDescarteDeVad({ reason, discardedAudioMs }) {
    this.#dispatch('transcript-discarded', { reason, text: null, discardedAudioMs });
  }

  sessionSpeech(opts = {}) {
    const tramos = [...this.#tramosCerrados.map((t) => t.sessionSpeech?.() ?? null),
                    this.#transcriptorCerrado?.sessionSpeech() ?? null,
                    this.#localTranscriber?.sessionSpeech() ?? null].filter(Boolean);
    const ultimo = tramos[tramos.length - 1];
    const fusion = tramos.length < 2 ? null : {
      ...ultimo,
      text: tramos.map((s) => s.text).filter(Boolean).join(' ').trim(),
      spokenMs: tramos.reduce((n, s) => n + (s.spokenMs ?? 0), 0),
      utterances: tramos.reduce((n, s) => n + (s.utterances ?? 0), 0),
      startMsEpoch: tramos.find((s) => s.startMsEpoch != null)?.startMsEpoch ?? null,
      endMsEpoch: [...tramos].reverse().find((s) => s.endMsEpoch != null)?.endMsEpoch ?? null,
      avgLogprobMean: (() => {
        let suma = 0, n = 0;
        for (const s of tramos) {
          if (s.avgLogprobMean === null || s.avgLogprobMean === undefined || !s.utterances) continue;
          suma += s.avgLogprobMean * s.utterances;
          n += s.utterances;
        }
        return n ? suma / n : null;
      })(),
      segments: tramos.length,
    };
    const base = fusion ?? tramos[0] ?? null;
    const r = base ? { ...base, cutBy: this.#cutBy } : null;
    if (opts.consume) this.forgetSessionSpeech();
    return r;
  }

  forgetSessionSpeech() {
    this.#localTranscriber?.olvidaSesion?.();
    this.#transcriptorCerrado?.olvidaSesion?.();
    this.#transcriptorCerrado = null;
    for (const t of this.#tramosCerrados) t.olvidaSesion?.();
    this.#tramosCerrados = [];
  }

  #cierraTramo(t) {
    const previo = this.#transcriptorCerrado;
    if (previo && previo !== t) this.#tramosCerrados.push(previo);
    this.#transcriptorCerrado = t;
  }

  #anotaCorte({ reason, when, executor = null, magnitude = null, magnitudeMs = null,
                thresholdMs = null }) {
    const previa = this.#cutBy;
    if (when === 'at-the-gate' && previa?.when === 'while-running') return;
    if (when === 'while-running' || !previa) this.#cutsTotal++;
    this.#cutBy = {
      reason, when, executor,
      atEpochMs: Date.now(),
      utterancesBefore: this.#cuentaIntervenciones(),
      magnitude, magnitudeMs, thresholdMs,
      cutsTotal: this.#cutsTotal,
    };
  }

  #cuentaIntervenciones() {
    try { return this.sessionSpeech()?.utterances ?? 0; } catch { return null; }
  }

  get transcriptionCutBy() { return this.#cutBy; }

  sessionReport() {
    const cq = this.captureQuality;
    const st = this.transcriptionStats;
    const speech = this.sessionSpeech();
    const porIntervencion = this.#latencias.map((m) => ({
      utteranceSeq: m.utteranceSeq ?? null,
      latencyMs: m.latencyMs ?? null,
      deviceCostMs: m.deviceCostMs ?? null,
      queueWaitMs: m.queueWaitMs ?? null,
      retryMs: m.retryMs ?? 0,
      inferenceMs: m.inferenceMs ?? null,
      closedBy: m.closedBy ?? null,
      discarded: m.discarded === true,
    }));
    const conMedida = porIntervencion.filter((u) => u.latencyMs !== null);
    const p50 = (xs) => {
      if (!xs.length) return null;
      const o = [...xs].sort((a, b) => a - b);
      return o[Math.floor(o.length / 2)];
    };
    return {
      version: VERSION,
      decisions: {
        delegate: this.delegate ?? null,
        captureRoute: cq.capture ?? null,
        models: { ...this.#models },
        transcription: this.#arranqueDeTranscripcion
          ? { ...this.#arranqueDeTranscripcion } : null,
      },
      capture: { fps: cq.fps, delegate: cq.delegate, route: cq.capture,
                 droppedWindow: cq.droppedWindow, droppedTotal: cq.droppedTotal,
                 cappedTotal: cq.cappedTotal },
      speech,
      latency: {
        perUtterance: porIntervencion,
        measured: conMedida.length,
        p50Ms: p50(conMedida.map((u) => u.latencyMs)),
        worstMs: conMedida.length ? Math.max(...conMedida.map((u) => u.latencyMs)) : null,
        worstDeviceCostMs: (() => {
          const v = porIntervencion.map((u) => u.deviceCostMs).filter((x) => x !== null);
          return v.length ? Math.max(...v) : null;
        })(),
        thresholdMs: TOLERABLE_LATENCY_MS,
        judged: this.#latenciasJuzgadas,
        excesses: this.#latenciasExcedidas,
        skippedAsDiscarded: this.#latenciasFueraPorDescarte,
        skippedAfterCut: this.#latenciasTrasCorte,
        skippedNoMagnitude: this.#latenciasSinMagnitud,
      },
      learnedAtStart: this.#aprendidoAlArrancar,
      transcriber: st,
      confidenceFilter: st?.confidenceFilter ?? null,
      cutBy: this.#cutBy,
    };
  }

  #laTranscripcionArranco(t) {
    if (this.#cutBy?.when === 'at-the-gate') {
      this.#cutBy = null;
      this.#cutsTotal = 0;
    }
    this.#localTranscriber = t;
  }

  #dejaDeJuzgar() {
    this.#juzgarElCoste = false;
    this.#historialCoste = [];
    this.#historialLatencia = [];
  }

  get transcriptionLoad() {
    return this.#cargaDeVoz ? { ...this.#cargaDeVoz } : null;
  }

  _ponEnMarchaLosGuardianes(t) {
    this.#historialCoste = [];
    this.#historialLatencia = [];
    this.#juzgarElCoste = true;
    t._onCost = (coste) => {
      const fps = this.captureQuality.fps;
      const thresholdMs = tolerableStallMs(fps);
      this.#costeAcumuladoMs += coste.stallMs ?? 0;
      const detalle = { ...coste, thresholdMs, fps,
                        accumulatedMs: this.#costeAcumuladoMs,
                        sessionFraction: this.#transcripcionDesde
                          ? this.#costeAcumuladoMs / Math.max(1, performance.now() - this.#transcripcionDesde)
                          : null };
      this.#dispatch('transcription-cost', detalle);
      if (coste.retry) return;
      recordWorstMeasurement({ stallMs: coste.stallMs ?? null });
      if (!this.#juzgarElCoste) return;
      if (coste.stallMs === null || thresholdMs === null) return;
      const j = judgeWithHysteresis(this.#historialCoste, coste.stallMs > thresholdMs);
      if (!j.veto) return;
      const reason = 'video-cost';
      console.warn(`[kodec] transcription DISABLED: ${j.exceeded} of the last ${j.outOf} utterances `
        + `stopped the video for longer than the pulse tolerates. The last one, ${coste.stallMs} ms, `
        + `and at ${fps.toFixed(1)} fps the ceiling is ${thresholdMs} ms before the 10 s window is `
        + 'lost. Video is the guaranteed service, so transcription is given up. Lower the capture '
        + 'load first — optional MediaPipe models (hands, body) are the expensive ones — and then '
        + 'lift the veto with forgetVideoVeto(). NOT forgetMemoryLimit(), which also erases what '
        + 'this device learned about memory. Note the veto is stored per executor and browser, not '
        + 'per model set: a lighter configuration inherits one recorded under a heavier one.');
      this.#dejaDeJuzgar();
      saveVideoVeto({ executor: coste.executor, stallMs: coste.stallMs, reason: 'stall',
                      baseFps: this.#fpsAlHabilitar,
                      model: t.model });
      this.#anotaCorte({ reason, when: 'while-running', executor: coste.executor,
                         magnitude: 'stallMs', magnitudeMs: coste.stallMs, thresholdMs });
      this.#dispatch('transcription-refused', { reason, ...detalle });
      this.#apagaPorVeto();
    };
    t._onLatencia = (m) => {
      const detalle = { ...m, thresholdMs: TOLERABLE_LATENCY_MS };
      this.#latencias.push(detalle);
      this.#dispatch('transcription-latency', detalle);
      recordWorstMeasurement({ latencyMs: m.latencyMs ?? null, deviceCostMs: m.deviceCostMs ?? null });
      if (!this.#juzgarElCoste) { this.#latenciasTrasCorte++; return; }
      const paraJuzgar = m.deviceCostMs ?? m.latencyMs;
      if (!(paraJuzgar > 0)) { this.#latenciasSinMagnitud++; return; }
      if (m.discarded === true) { this.#latenciasFueraPorDescarte++; return; }
      this.#latenciasJuzgadas++;
      if (paraJuzgar > TOLERABLE_LATENCY_MS) this.#latenciasExcedidas++;
      const j = judgeWithHysteresis(this.#historialLatencia, paraJuzgar > TOLERABLE_LATENCY_MS);
      if (!j.veto) return;
      const reason = 'slow-transcription';
      console.warn(`[kodec] transcription DISABLED: ${j.exceeded} of the last ${j.outOf} utterances `
        + `cost more than ${TOLERABLE_LATENCY_MS} ms of recognition. The last one, ${paraJuzgar} ms `
        + `(${m.inferenceMs} of inference). The text arrived ${m.latencyMs} ms after the person `
        + `stopped speaking, with ${m.queueWaitMs ?? '?'} ms of queue wait. The video is intact: what `
        + 'is useless is text arriving so late that the session closes without it. The lever '
        + 'here is a lighter model or quantization, not the capture load: the video was never the '
        + 'problem. Then lift the veto with forgetVideoVeto(). NOT forgetMemoryLimit(), which also '
        + 'erases what this device learned about memory.');
      this.#dejaDeJuzgar();
      const magnitudeName = m.deviceCostMs === null || m.deviceCostMs === undefined
        ? 'latencyMs' : 'deviceCostMs';
      saveVideoVeto({ executor: m.executor, latencyMs: paraJuzgar, reason: 'latency',
                      model: t.model, magnitude: magnitudeName });
      this.#anotaCorte({ reason, when: 'while-running', executor: m.executor,
                         magnitude: magnitudeName,
                         magnitudeMs: paraJuzgar, thresholdMs: TOLERABLE_LATENCY_MS });
      this.#dispatch('transcription-refused', { reason, ...detalle });
      this.#apagaPorVeto();
    };
  }

  get transcriptionStats() {
    const t = this.#localTranscriber ?? this.#transcriptorCerrado;
    if (!t) return null;
    return { transcriber: t.stats ?? null, vad: t.vadStats ?? null, sileroReady: t.sileroReady,
             usesWorker: t.usesWorker, workerFailedBecause: t.workerFailedBecause ?? null,
             workerBlockedByCsp: t.workerBlockedByCsp === true,
             pending: typeof t.pending === 'number' ? t.pending : null,
             modelLoad: t.modelLoad ?? null,
             confidenceFilter: t.confidenceFilter,
             cutBy: this.#cutBy };
  }

  get vadStats() { return this.#localTranscriber?.vadStats ?? null; }

  async disableLocalTranscription() {
    const espera = this.#esperandoVozDelHandle;
    if (espera) {
      if (this.#keepUnadopted || this.#keepModels) {
        espera.desiste = true;
        this.#esperandoVozDelHandle = null;
        if (espera.aparcada && !this.#vozAparcada) this.#vozAparcada = espera.h;
      }
      else espera.h._liberaVoz(null, 'stopped');
    }
    if (this.#fichaHabilitando) {
      this.#fichaHabilitando.cancelada = true;
      this.#fichaHabilitando = null;
      this.#habilitando = null;
      const cargando = this.#transcriptorCargando;
      this.#transcriptorCargando = null;
      try { cargando?.dispose?.(); } catch {   }
    }
    if (espera?.desiste) espera.ctl.abort();
    const porVeto = this.#apagandoPorVeto;
    if (!this.#localTranscriber) return;
    const t = this.#localTranscriber;
    this.#localTranscriber = null;
    this.#cierraTramo(t);
    this.#dejaDeJuzgar();
    const paradas = this.#paradas;
    this.#transcriptorDrenando = t;
    try { await t.endStream(); } catch {   }
    finally { if (this.#transcriptorDrenando === t) this.#transcriptorDrenando = null; }
    if (this.#keepModels && !porVeto && this.#paradas === paradas && this.#running && !this.#offline
        && !this.#localTranscriber && !this.#transcriptorCargando && !this.#fichaHabilitando
        && !t._cerrado && !t._motorMuerto() && !t._ultimaFallo && Kodec.keepHeldBack().speech === null) {
      this.#aparcaVoz(t);
    } else {
      try { t.dispose(); } catch {   }
    }
    this.#audioWorklet?.port.postMessage({ rawBuf: false });
    this.#dispatch('local-transcription-disabled');
  }

  #apagaPorVeto() {
    this.#vozVetada = true;
    this.#apagandoPorVeto = true;
    try { this.disableLocalTranscription?.(); } finally { this.#apagandoPorVeto = false; }
  }

  #aparcaVoz(t) {
    this.#vozAparcada?._liberaVoz(null, 'superseded');
    const h = new KodecPrepared(PREPARADO_INTERNO);
    h._dueno = this;
    const v = h._voz;
    v.pedida = true;
    v.origen = 'stop';
    v.cfg = this.#cfgVoz;
    h.transcription = this.#transcripcionVoz;
    Object.assign(h._etapas, this.#etapasVoz);
    asientaAsa(h, [cedeVoz(v, t, Kodec._topeQuietudMs)]);
    this.#vozAparcada = h;
  }

  #wsUrl() {
    if (!this.#sessionToken) return this.#endpoint;
    const sep = this.#endpoint.includes('?') ? '&' : '?';
    return `${this.#endpoint}${sep}token=${encodeURIComponent(this.#sessionToken)}`;
  }

  #avisaTransporteEnClaro(what) {
    if (/^wss:/i.test(this.#endpoint)) return;
    if (/^ws:\/\/(localhost|127\.0\.0\.1|\[::1\])(:|\/|$)/i.test(this.#endpoint)) return;
    console.warn(`[kodec] ${what} is about to travel over ws:// IN THE CLEAR. Use wss:// in `
      + 'production: what is being sent is personal data and, with the face, biometric.');
    this.#dispatch('insecure-transport', { endpoint: this.#endpoint, what });
  }

  #inspectAudioProcessing(track) {
    const s = track.getSettings?.() ?? {};
    const read = (k) => (s[k] === true ? AQ_ON : s[k] === false ? AQ_OFF : AQ_UNKNOWN);
    const agc = read('autoGainControl');
    const ns  = read('noiseSuppression');
    const ec  = read('echoCancellation');
    const trust = (agc === AQ_OFF && ns === AQ_OFF && ec === AQ_OFF) ? 1 : 0;
    this.#audioProcessing = { agc, ns, ec, trust };

    const on = [['autoGainControl', agc], ['noiseSuppression', ns], ['echoCancellation', ec]]
      .filter(([, v]) => v === AQ_ON).map(([k]) => k);
    if (on.length) {
      console.warn(`[kodec] the audio track has ${on.join('/')} enabled; open it with those `
                 + 'constraints set to false so the affective features are not damaged '
                 + '(CAPTURE-SPEC.md)');
      this.#dispatch('audio-processing-on', { enabled: on });
    }
    if (agc === AQ_UNKNOWN) {
      console.warn('[kodec] the audio track does not report autoGainControl (WebKit/iOS does not '
                 + 'implement that constraint, and a track from captureStream() or a generator has none): '
                 + 'the intensity features (energy, shimmer) are marked as untrusted');
    }
    const NAME = { [AQ_UNKNOWN]: 'unknown', [AQ_OFF]: 'off', [AQ_ON]: 'on' };
    this.#dispatch('audio-quality', {
      agc: NAME[agc], ns: NAME[ns], ec: NAME[ec], trust: trust === 1,
    });
  }

  toFrameTime(domHighResTimeStamp = performance.now()) {
    if (!this.#sessionId) return null;
    return (domHighResTimeStamp + this.#wallClockOffset) / 1000;
  }

  get timeBase() {
    if (!this.#sessionId) return null;
    return {
      session:             this.#sessionId,
      wallClockOffset:     this.#wallClockOffset,
      videoClockOffset:    this.#videoClockOffset,
      videoAnchorSettled:  this.#videoOffsetSamples >= 10,
      captureMode:         this.#captureMode,
      videoTimestampField: this.#rvfcTsField,
      wireVersion:         KPN_WIRE_VERSION,
    };
  }

  get audioQuality() {
    const NAME = { [AQ_UNKNOWN]: 'unknown', [AQ_OFF]: 'off', [AQ_ON]: 'on' };
    const { agc, ns, ec, trust } = this.#audioProcessing;
    return { agc: NAME[agc], ns: NAME[ns], ec: NAME[ec], trust: trust === 1 };
  }

  get #wsAbierto() {
    return !!this.#ws && this.#ws.readyState === this.#ws.OPEN;
  }

  #connectWS() {
    this.#avisaTransporteEnClaro('the KPN frame (478 face landmarks, the voice mel spectrogram and, '
      + 'if you transcribe, the text)');
    const ws = new WebSocket(this.#wsUrl());
    this.#ws = ws;
    ws.binaryType = 'arraybuffer';
    ws.onopen    = () => this.#dispatch('status', 'connected');
    ws.onerror   = () => this.#dispatch('status', 'ws-error');
    ws.onmessage = ({ data }) => {
      try { this.#dispatch('response', JSON.parse(data)); } catch {}
    };
    ws.onclose = ({ code }) => {
      if (this.#running && code !== 1000) {
        this.#dispatch('status', 'reconnecting');
        this.#reconnectTimer = setTimeout(() => this.#connectWS(), 2000);
      }
    };
  }

  async #arrancaAudioConPlazo(stream) {
    this.#audioStartError = null;
    let temporizador = null;
    let vencido = false;
    const plazo = new Promise((resolver) => {
      temporizador = setTimeout(() => { vencido = true; resolver(); }, AUDIO_START_TIMEOUT_MS);
    });
    const parada = new Promise((resolver) => { this.#cortaEsperaAudio = () => resolver(undefined); });
    const corteAudio = this.#cortaEsperaAudio;
    const arranque = this.#startAudio(stream);
    arranque.catch((e) => {
      if (vencido && this.#running && !this.#audioStartError) {
        this.#audioStartError = String(e?.message ?? e);
        this.#dispatch('error', { code: 'audio-start-failed', message: this.#audioStartError });
      }
    });
    try {
      await Promise.race([arranque, plazo, parada]);
    } catch (e) {
      if (this.#running) {
        this.#audioStartError = String(e?.message ?? e);
        this.#dispatch('error', { code: 'audio-start-failed', message: this.#audioStartError });
      }
      return;
    } finally {
      clearTimeout(temporizador);
      if (this.#cortaEsperaAudio === corteAudio) this.#cortaEsperaAudio = null;
    }
    if (vencido && this.#running) {
      this.#dispatch('error', {
        code: 'audio-suspended',
        message: `audio did not start within ${AUDIO_START_TIMEOUT_MS} ms; the session continues `
               + 'with video only. On iOS this usually means start() was not called inside a user gesture.',
      });
    }
  }

  async #startAudio(stream) {
    const track = stream.getAudioTracks()[0];
    if (!track) {
      this.#dispatch('error', {
        code: 'no-audio-track',
        message: 'the stream has no audio track; every audio feature will be zero and the session '
               + 'continues with video only',
      });
      return;
    }
    this.#audioTrack = track;
    this.#inspectAudioProcessing(track);
    const blob    = new Blob([AUDIO_WORKLET_SRC], { type: 'application/javascript' });
    const blobUrl = URL.createObjectURL(blob);
    const ctx = new AudioContext();
    this.#audioCtx = ctx;
    if (ctx.state === 'suspended') await ctx.resume();
    if (!this.#running || this.#audioCtx !== ctx) { try { ctx.close(); } catch {} return; }
    try {
      await ctx.audioWorklet.addModule(blobUrl);
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
    if (!this.#running || this.#audioCtx !== ctx) { try { ctx.close(); } catch {} return; }
    const src     = ctx.createMediaStreamSource(new MediaStream([track]));
    const worklet = new AudioWorkletNode(ctx, 'kodec-audio-processor');
    worklet.port.onmessage = ({ data }) => {
      this.#audioData = data;
      if (this.#localTranscriber && data.rawBuf) {
        this.#localTranscriber.pushAudio(data.rawBuf, this.#audioCtx.sampleRate, data.startFrame);
      }
    };
    src.connect(worklet);
    this.#audioWorklet = worklet;
  }

  async #runVideoLoop(stream) {
    if (this.#captureMode === 'rvfc') return this.#runVideoLoopRvfc(stream);
    return this.#runVideoLoopMstp(stream);
  }

  async #runVideoLoopRvfc(stream) {
    const video    = await this.#ensureVideoElement(stream);
    if (!video || !this.#running) return;
    const interval = 1000 / this.#fps;

    const onFrame = (now, metadata) => {
      this.#rvfcHandle = null;
      if (!this.#running || this.#videoEl !== video) return;
      this.#rvfcHandle = video.requestVideoFrameCallback(onFrame);

      if (!this.#aceptaFotograma(now, interval)) return;
      const w = video.videoWidth, h = video.videoHeight;
      if (!w || !h) return;
      this.#lastFrameTs = now;
      this.#rvfcTsField ??= (metadata?.captureTime !== undefined) ? 'captureTime' : 'expectedDisplayTime';
      this.#processFrame(video, w, h, metadata?.[this.#rvfcTsField] ?? now);
    };

    this.#rvfcHandle = video.requestVideoFrameCallback(onFrame);
  }

  #vigilaPistas(stream) {
    const pistas = [...(stream.getVideoTracks?.() ?? []), ...(stream.getAudioTracks?.() ?? [])];
    const { signal } = this.#pistaAbort;
    for (const pista of pistas) {
      pista.addEventListener?.('ended', () => {
        if (!this.#running) return;
        this.#dispatch('error', {
          code: 'track-ended',
          kind: pista.kind,
          message: `the ${pista.kind} track ended; the device may have been disconnected`,
        });
      }, { signal });
    }
  }

  #startStallWatchdog() {
    clearInterval(this.#stallTimer);
    this.#retiraVisibilidadVigilante();
    let warned = false;
    let ultimoTick = performance.now();
    const oculta = () => globalThis.document?.hidden === true;
    let ocultaEnHueco = oculta();
    this.#stallVisibilidad = () => { if (oculta()) ocultaEnHueco = true; };
    globalThis.document?.addEventListener?.('visibilitychange', this.#stallVisibilidad);
    this.#stallTimer = setInterval(() => {
      const ahora = performance.now();
      const huecoTick = ahora - ultimoTick;
      ultimoTick = ahora;
      const ocultaDurante = ocultaEnHueco || oculta();
      ocultaEnHueco = oculta();
      if (!this.#running) return;
      if (huecoTick > STALL_TIMEOUT_MS) {
        this.#dispatch('status', 'stalled');
        this.#dispatch('error', { code: 'capture-stalled', idleMs: Math.round(huecoTick),
                                  cause: 'main-thread-blocked', hidden: ocultaDurante });
        warned = true;
        return;
      }
      const idle = ahora - this.#lastFrameTs;
      if (idle > STALL_TIMEOUT_MS) {
        this.#videoEl?.play?.().catch(() => {   });
        if (!warned) {
          warned = true;
          this.#dispatch('status', 'stalled');
          this.#dispatch('error', { code: 'capture-stalled', idleMs: Math.round(idle),
                                    cause: 'no-frames' });
        }
      } else {
        warned = false;
      }
    }, STALL_CHECK_MS);
    this.#stallTimer?.unref?.();
  }

  #retiraVisibilidadVigilante() {
    if (!this.#stallVisibilidad) return;
    globalThis.document?.removeEventListener?.('visibilitychange', this.#stallVisibilidad);
    this.#stallVisibilidad = null;
  }

  async #ensureVideoElement(stream) {
    if (this.#videoEl) return this.#videoEl;
    const v = document.createElement('video');
    const vTrack = stream.getVideoTracks?.()[0];
    v.srcObject   = vTrack ? new MediaStream([vTrack]) : stream;
    v.muted       = true;
    v.playsInline = true;
    v.setAttribute('playsinline', '');
    v.setAttribute('muted', '');
    v.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:1px;opacity:0;pointer-events:none;z-index:-1';
    v.addEventListener('pause', () => {
      if (this.#running && this.#videoEl === v) v.play().catch(() => {   });
    });
    (document.body ?? document.documentElement).appendChild(v);
    this.#videoEl = v;
    try {
      await v.play();
    } catch (e) {
      if (!this.#running || this.#videoEl !== v) return null;
      console.error('[Kodec] video.play() failed:', e);
      this.#dispatch('error', { code: 'video-play-failed', message: String(e?.message ?? e) });
      this.#teardownVideoElement();
      return null;
    }
    return v;
  }

  #teardownVideoElement() {
    clearInterval(this.#stallTimer);
    this.#stallTimer = null;
    this.#retiraVisibilidadVigilante();
    const v = this.#videoEl;
    if (!v) return;
    this.#videoEl = null;
    try { if (this.#rvfcHandle && v.cancelVideoFrameCallback) v.cancelVideoFrameCallback(this.#rvfcHandle); } catch {   }
    this.#rvfcHandle = null;
    try { v.pause(); } catch {   }
    v.srcObject = null;
    v.remove();
  }

  async #runVideoLoopMstp(stream) {
    const track    = stream.getVideoTracks()[0];
    if (!track) return;
    const interval = 1000 / this.#fps;
    const reader   = new MediaStreamTrackProcessor({ track }).readable.getReader();

    while (this.#running) {
      const { done, value: frame } = await reader.read();
      if (done || !this.#running) { frame?.close(); break; }

      const now = performance.now();
      if (!this.#aceptaFotograma(now, interval)) {
        frame.close();
        continue;
      }
      this.#lastFrameTs = now;

      try {
        this.#processFrame(frame, frame.displayWidth, frame.displayHeight, frame.timestamp / 1000);
      } finally {
        frame.close();
      }
    }

    reader.cancel();
  }

  #marcaMp(rawFrameTs) {
    return this.#baseTsSesion === null ? this.#ultimoTsMp + 1
                                       : rawFrameTs - this.#baseTsSesion + this.#tsMpInicial + 1;
  }

  #processFrame(src, w, h, rawFrameTs, epochTs = null) {
    if (this.#recargando || !this.#faceLandmarker) return;
    if (!this.#offline && CARAS_SIN_CONTEXTO.has(this.#faceLandmarker)) {
      if (this.#running) this.#caraPerdida(true);
      return;
    }
    {
      let ts;
      if (epochTs === null) {
        const delta = Date.now() - rawFrameTs;
        if (this.#videoOffsetSamples < 10) {
          this.#videoClockOffset = Math.min(this.#videoClockOffset ?? Infinity, delta);
          this.#videoOffsetSamples++;
        }
        ts = rawFrameTs + this.#videoClockOffset;
      } else {
        ts = epochTs;
      }
      if (this.#baseTsSesion === null) { this.#baseTsSesion = rawFrameTs; this.#tsMpInicial = this.#ultimoTsMp; }
      const frameTs    = this.#marcaMp(rawFrameTs);
      if (!_avanzaUnMicro(this.#ultimoTsMp, frameTs)) { this.#lastFrameTs = this.#ultimoAvanceTs; return; }
      this.#ultimoTsMp = frameTs;
      this.#ultimoAvanceTs = this.#lastFrameTs;
      let faceResult, handResult, poseResult, rppg = { r: 0, g: 0, b: 0 };
      let rppgRegions = { forehead: 0, left_cheek: 0, right_cheek: 0, nose: 0, chin: 0 };
      try {
        this.#captureRppgFrame(src, w, h);
        const mpInput = this.#applyGammaIfNeeded(src, w, h) ?? this.#offscreen;
        faceResult = this.#faceLandmarker.detectForVideo(mpInput, frameTs);
        if (faceResult.faceLandmarks?.length) {
          rppg = this.#extractRppgRoi(faceResult.faceLandmarks[0]);
          rppgRegions = this.#extractRppgRegions(faceResult.faceLandmarks[0]);
          this.#prevFaceBbox = _landmarksBbox(faceResult.faceLandmarks[0], this.#offscreen.width, this.#offscreen.height);
        } else {
          this.#prevFaceBbox = null;
        }
        handResult = this.#handLandmarker ? this.#handLandmarker.detectForVideo(mpInput, frameTs) : _SIN_DETECCION;
        poseResult = this.#poseLandmarker ? this.#poseLandmarker.detectForVideo(mpInput, frameTs) : _SIN_DETECCION;
        this.#dropSeguidos = 0;
        this.#procesadosDesdeCarga++;
      } catch (e) {
        console.error('[Kodec] frame error (frame dropped):', e);
        this.#dropParcial++;
        if (this.#dropTotal < U16_MAX) this.#dropTotal++;
        this.#dispatch('frame-dropped', {
          message: String(e?.message ?? e),
          total: this.#dropTotal,
        });
        this.#dropSeguidos++;
        if (!this.#offline && this.#running && this.#procesadosDesdeCarga === 0
            && this.#dropSeguidos >= Kodec._caidasCaraPerdida
            && (this.#caraPreparada || this.#recargasSesion > 0)) {
          this.#caraPerdida();
          return;
        }
      }

      if (faceResult && handResult && poseResult) {
        this.#handleResult(faceResult, handResult, poseResult, rppg, rppgRegions, ts);
      }
    }
  }

  #captureRppgFrame(src, w, h) {
    if (this.#offscreen.width !== w || this.#offscreen.height !== h) {
      this.#offscreen.width  = w;
      this.#offscreen.height = h;
      this.#offscreenCtx = null;
    }
    if (!this.#offscreenCtx) this.#offscreenCtx = this.#offscreen.getContext('2d', { willReadFrequently: true });
    this.#offscreenCtx.drawImage(src, 0, 0);
  }

  #applyGammaIfNeeded(src, w, h) {
    this.#lastFaceLuma = null;
    if (!this.#prevFaceBbox) {
      this.#lastGamma = { applied: false, gamma: 0 };
      return null;
    }
    const bb = this.#prevFaceBbox;
    const bx = Math.min(Math.max(0, bb.x), Math.max(0, w - 1));
    const by = Math.min(Math.max(0, bb.y), Math.max(0, h - 1));
    const bw = Math.min(bb.w, w - bx);
    const bh = Math.min(bb.h, h - by);
    if (bw <= 0 || bh <= 0 || !this.#offscreenCtx) {
      this.#lastGamma = { applied: false, gamma: 0 };
      return null;
    }
    const faceData = this.#offscreenCtx.getImageData(bx, by, bw, bh);
    const luma  = faceLuma(faceData, { x: 0, y: 0, w: bw, h: bh });
    if (!luma) {
      this.#lastGamma = { applied: false, gamma: 0 };
      return null;
    }
    const raw   = luma.gamma;
    const gamma = Math.round(raw * 100) / 100;
    this.#lastFaceLuma = { median: Math.round(luma.median * 10) / 10, gamma,
                           corrected: gamma < GAMMA_THRESHOLD };
    if (gamma >= GAMMA_THRESHOLD) {
      this.#lastGamma = { applied: false, gamma: 0 };
      return null;
    }

    if (this.#correctionCanvas.width !== w || this.#correctionCanvas.height !== h) {
      this.#correctionCanvas.width  = w;
      this.#correctionCanvas.height = h;
      this.#correctionCtx = null;
    }
    if (!this.#correctionCtx) this.#correctionCtx = this.#correctionCanvas.getContext('2d');
    const imgData = this.#offscreenCtx.getImageData(0, 0, w, h);
    this.#lastGamma = { applied: true, gamma };
    this.#correctionCtx.putImageData(applyGammaLut(imgData, raw), 0, 0);
    return this.#correctionCanvas;
  }

  #extractRppgRoi(landmarks) {
    const ctx = this.#offscreenCtx;
    if (!ctx) return { r: 0, g: 0, b: 0 };
    const w = this.#offscreen.width, h = this.#offscreen.height;
    const bbox = _landmarksBbox(landmarks, w, h);
    if (bbox.w <= 0 || bbox.h <= 0) return { r: 0, g: 0, b: 0 };
    const d = ctx.getImageData(bbox.x, bbox.y, bbox.w, bbox.h).data;
    let g = 0;
    const n = d.length / 4;
    for (let i = 0; i < d.length; i += 4) { g += d[i + 1]; }
    return { r: 0, g: g / n / 255, b: 0 };
  }

  #extractRppgRegions(landmarks) {
    const ctx = this.#offscreenCtx;
    if (!ctx) return { forehead: 0, left_cheek: 0, right_cheek: 0, nose: 0, chin: 0 };
    const w = this.#offscreen.width, h = this.#offscreen.height;

    const sampleRegion = (indices) => {
      let minX = 1, minY = 1, maxX = 0, maxY = 0, count = 0;
      for (const i of indices) {
        const lm = landmarks[i];
        if (!lm) continue;
        if (lm.x < minX) minX = lm.x;
        if (lm.y < minY) minY = lm.y;
        if (lm.x > maxX) maxX = lm.x;
        if (lm.y > maxY) maxY = lm.y;
        count++;
      }
      if (!count) return 0;
      const x  = Math.max(0, Math.floor(minX * w));
      const y  = Math.max(0, Math.floor(minY * h));
      const bw = Math.min(w - x, Math.ceil((maxX - minX) * w));
      const bh = Math.min(h - y, Math.ceil((maxY - minY) * h));
      if (bw <= 0 || bh <= 0) return 0;
      const d = ctx.getImageData(x, y, bw, bh).data;
      let g = 0;
      const n = d.length / 4;
      for (let i = 0; i < d.length; i += 4) g += d[i + 1];
      return g / n / 255;
    };

    return {
      forehead:    sampleRegion([10, 108, 151, 337, 299]),
      left_cheek:  sampleRegion([234, 116, 123, 147, 187, 50]),
      right_cheek: sampleRegion([454, 345, 352, 376, 411, 280]),
      nose:        sampleRegion([1, 4, 5, 6, 197]),
      chin:        sampleRegion([152, 175, 199, 200]),
    };
  }

  #handleResult(faceResult, handResult, poseResult, rppg, rppgRegions, ts) {
    const faceLandmarks  = faceResult.faceLandmarks?.length   ? faceResult.faceLandmarks[0]   : null;
    const blendshapes    = faceResult.faceBlendshapes?.length ? faceResult.faceBlendshapes[0] : null;
    const pose           = faceResult.facialTransformationMatrixes?.length
      ? extractEuler(faceResult.facialTransformationMatrixes[0]) : null;
    const hands          = handResult.landmarks      ?? [];
    const handsWorld     = handResult.worldLandmarks ?? [];
    const handedness     = handResult.handedness     ?? [];
    const bodyLandmarks  = poseResult.landmarks?.[0]      ?? null;
    const bodyWorld      = poseResult.worldLandmarks?.[0] ?? null;
    this.#transmit(faceLandmarks, blendshapes, pose, rppg, rppgRegions, hands, handsWorld, handedness, bodyLandmarks, bodyWorld, ts);
  }

  #transmit(faceLandmarks, blendshapes, pose, rppg, rppgRegions, hands, handsWorld, handedness, bodyLandmarks, bodyWorld, ts) {
    const seq   = this.#seq++;
    const tsMs  = ts;
    const audio = this.#audioData;
    const luma = () => (this.#lastFaceLuma ? { ...this.#lastFaceLuma } : null);

    const buf = this._packFrame(seq, tsMs, faceLandmarks, blendshapes, pose, rppg, rppgRegions, audio, hands, handsWorld, handedness, bodyLandmarks, bodyWorld, this.#lastGamma);
    if (!buf) return;
    this.#tramasVentana++;
    if (this.#wsAbierto) {
      this.#ws.send(buf);
    }

    this.#dispatch('packet', {
      session: this.#sessionId,
      seq,
      t:     tsMs / 1000,
      face:  { detected: !!faceLandmarks, n_landmarks: faceLandmarks?.length ?? 0, pose,
               luma: luma() },
      rppg:  { r: +rppg.r.toFixed(4), g: +rppg.g.toFixed(4), b: +rppg.b.toFixed(4) },
      rppg_regions: {
        forehead:    +rppgRegions.forehead.toFixed(4),
        left_cheek:  +rppgRegions.left_cheek.toFixed(4),
        right_cheek: +rppgRegions.right_cheek.toFixed(4),
        nose:        +rppgRegions.nose.toFixed(4),
        chin:        +rppgRegions.chin.toFixed(4),
      },
      gamma: { applied: this.#lastGamma.applied, val: this.#lastGamma.applied ? this.#lastGamma.gamma : 0 },
      audio: {
        energy: audio.energy, zcr: audio.zcr, vad: audio.vad,
        f0: audio.f0, voiced: !!audio.voiced, hnr: audio.hnr,
        centroid: audio.centroid, rolloff: audio.rolloff,
        f1: audio.f1, f2: audio.f2,
      },
      hands: hands.length,
      body:  !!bodyLandmarks,
      models: { ...this.#models },
      frame_bytes: FRAME_SIZE,
    });

    this.#dispatch('landmarks', {
      clientTsMs:  Math.round(tsMs),
      landmarks:   faceLandmarks ? faceLandmarks.map(lm => [lm.x, lm.y, lm.z]) : [],
      blendshapes: blendshapes?.categories ? blendshapes.categories.map(c => c.score) : [],
      faceLuma:    luma(),
      meta: {
        wire:         1,
        extractor:    'kodec',
        space:        'frame',
        z:            'mediapipe_width',
        mode:         'VIDEO',
        thresholds:   [0.3, 0.3, 0.3],
        image_width:  this.#offscreen.width,
        image_height: this.#offscreen.height,
        delegate:     this.#delegateUsed,
        client_ts_ms: Math.round(tsMs),
        capture:      this.#captureMode,
      },
    });
    if (this.#enProcessFrame) this.#salidaFrame = { clientTsMs: Math.round(tsMs), faceDetected: !!faceLandmarks,
                                                    faceLuma: luma() };
  }

  _packFrame(seq, tsMs, faceLandmarks, blendshapes, pose, rppg, rppgRegions, audio, hands, handsWorld, handedness, bodyLandmarks, bodyWorld, gamma, aq = this.#audioProcessing, cq = this.#calidadCapturaCable()) {
    const buf = new ArrayBuffer(FRAME_SIZE);
    const dv  = new DataView(buf);
    const u8  = new Uint8Array(buf);
    let off = 0;

    u8.set(_MAGIC, 0); off = 4;
    dv.setUint32(off, seq >>> 0, true);    off += 4;
    dv.setFloat64(off, tsMs / 1000, true); off += 8;
    dv.setUint8(off, faceLandmarks ? 1 : 0);       off += 1;
    dv.setUint8(off, gamma.applied ? 1 : 0);        off += 1;
    dv.setUint8(off, _encodeGamma(gamma.applied ? gamma.gamma : 0)); off += 1;
    dv.setUint8(off, KPN_WIRE_VERSION); off += 1;

    if (faceLandmarks) {
      for (let i = 0; i < N_FACE_LM; i++) {
        const lm = faceLandmarks[i] ?? { x: 0, y: 0, z: 0 };
        dv.setFloat32(off, lm.x, true); off += 4;
        dv.setFloat32(off, lm.y, true); off += 4;
        dv.setFloat32(off, lm.z, true); off += 4;
      }
    } else {
      off += N_FACE_LM * 12;
    }

    dv.setFloat32(off, pose?.pitch ?? 0, true); off += 4;
    dv.setFloat32(off, pose?.yaw   ?? 0, true); off += 4;
    dv.setFloat32(off, pose?.roll  ?? 0, true); off += 4;

    dv.setFloat32(off, rppg.r, true); off += 4;
    dv.setFloat32(off, rppg.g, true); off += 4;
    dv.setFloat32(off, rppg.b, true); off += 4;

    const mel = audio.mel ?? _ZERO_MEL;
    for (let i = 0; i < N_MEL; i++) { dv.setFloat32(off, mel[i], true); off += 4; }
    const mfcc = audio.mfcc ?? _ZERO_MFCC;
    for (let i = 0; i < N_MFCC; i++) { dv.setFloat32(off, mfcc[i], true); off += 4; }
    const delta = audio.delta ?? _ZERO_MFCC;
    for (let i = 0; i < N_MFCC; i++) { dv.setFloat32(off, delta[i], true); off += 4; }
    const ddelta = audio.ddelta ?? _ZERO_MFCC;
    for (let i = 0; i < N_MFCC; i++) { dv.setFloat32(off, ddelta[i], true); off += 4; }
    dv.setFloat32(off, audio.f0     ?? 0,   true); off += 4;
    dv.setFloat32(off, audio.voiced ?? 0,   true); off += 4;
    dv.setFloat32(off, audio.hnr    ?? -40, true); off += 4;
    dv.setFloat32(off, audio.aperiodicity ?? 0, true); off += 4;
    dv.setFloat32(off, audio.shimmer ?? 0, true); off += 4;
    dv.setFloat32(off, audio.centroid ?? 0, true); off += 4;
    dv.setFloat32(off, audio.spread   ?? 0, true); off += 4;
    dv.setFloat32(off, audio.rolloff  ?? 0, true); off += 4;
    dv.setFloat32(off, audio.flux     ?? 0, true); off += 4;
    dv.setFloat32(off, audio.flatness ?? 0, true); off += 4;
    dv.setFloat32(off, audio.f1  ?? 0, true); off += 4;
    dv.setFloat32(off, audio.f2  ?? 0, true); off += 4;
    dv.setFloat32(off, audio.f3  ?? 0, true); off += 4;
    dv.setFloat32(off, audio.bw1 ?? 0, true); off += 4;
    dv.setFloat32(off, audio.bw2 ?? 0, true); off += 4;
    dv.setFloat32(off, audio.energy,           true); off += 4;
    dv.setFloat32(off, audio.zcr,              true); off += 4;
    dv.setFloat32(off, audio.vad ? 1.0 : 0.0, true); off += 4;

    if (blendshapes?.categories?.length) {
      for (let i = 0; i < N_BS; i++) {
        dv.setFloat32(off, blendshapes.categories[i]?.score ?? 0, true);
        off += 4;
      }
    } else {
      off += N_BS * 4;
    }

    dv.setUint8(off, hands.length); off += 1;
    off += 3;

    for (let h = 0; h < 2; h++) {
      const normLm  = hands[h]      ?? null;
      const worldLm = handsWorld[h] ?? null;
      const side    = handedness[h]?.categories?.[0];

      dv.setUint8(off, normLm ? (side?.categoryName === 'Right' ? 1 : 0) : 255); off += 1;
      off += 3;
      dv.setFloat32(off, side?.score ?? 0, true); off += 4;

      if (normLm) {
        for (let i = 0; i < N_HAND_LM; i++) {
          const lm = normLm[i] ?? { x: 0, y: 0, z: 0 };
          dv.setFloat32(off, lm.x, true); off += 4;
          dv.setFloat32(off, lm.y, true); off += 4;
          dv.setFloat32(off, lm.z, true); off += 4;
        }
      } else {
        off += N_HAND_LM * 12;
      }

      if (worldLm) {
        for (let i = 0; i < N_HAND_LM; i++) {
          const lm = worldLm[i] ?? { x: 0, y: 0, z: 0 };
          dv.setFloat32(off, lm.x, true); off += 4;
          dv.setFloat32(off, lm.y, true); off += 4;
          dv.setFloat32(off, lm.z, true); off += 4;
        }
      } else {
        off += N_HAND_LM * 12;
      }
    }

    dv.setUint8(off, bodyLandmarks ? 1 : 0); off += 1;
    off += 3;

    if (bodyLandmarks) {
      for (let i = 0; i < N_POSE_LM; i++) {
        const lm = bodyLandmarks[i] ?? { x: 0, y: 0, z: 0, visibility: 0 };
        dv.setFloat32(off, lm.x,              true); off += 4;
        dv.setFloat32(off, lm.y,              true); off += 4;
        dv.setFloat32(off, lm.z,              true); off += 4;
        dv.setFloat32(off, lm.visibility ?? 0, true); off += 4;
      }
    } else {
      off += N_POSE_LM * 16;
    }

    if (bodyWorld) {
      for (let i = 0; i < N_POSE_LM; i++) {
        const lm = bodyWorld[i] ?? { x: 0, y: 0, z: 0 };
        dv.setFloat32(off, lm.x, true); off += 4;
        dv.setFloat32(off, lm.y, true); off += 4;
        dv.setFloat32(off, lm.z, true); off += 4;
      }
    } else {
      off += N_POSE_LM * 12;
    }

    dv.setFloat32(off, rppgRegions.forehead,    true); off += 4;
    dv.setFloat32(off, rppgRegions.left_cheek,  true); off += 4;
    dv.setFloat32(off, rppgRegions.right_cheek, true); off += 4;
    dv.setFloat32(off, rppgRegions.nose,        true); off += 4;
    dv.setFloat32(off, rppgRegions.chin,        true); off += 4;

    dv.setUint8(off, aq?.agc   ?? AQ_UNKNOWN); off += 1;
    dv.setUint8(off, aq?.ns    ?? AQ_UNKNOWN); off += 1;
    dv.setUint8(off, aq?.ec    ?? AQ_UNKNOWN); off += 1;
    dv.setUint8(off, aq?.trust ?? 0);          off += 1;

    dv.setUint8(off, MODEL_ON);                                          off += 1;
    dv.setUint8(off, this.#models.hands ? MODEL_ON : MODEL_OFF);         off += 1;
    dv.setUint8(off, this.#models.body  ? MODEL_ON : MODEL_OFF);         off += 1;
    dv.setUint8(off, 0);                                                 off += 1;

    dv.setUint8( off, cq.delegate);                                      off += 1;
    dv.setUint8( off, cq.capture);                                       off += 1;
    dv.setUint16(off, cq.fpsX100,    true);                              off += 2;
    dv.setUint16(off, cq.dropWindow, true);                              off += 2;
    dv.setUint16(off, cq.dropTotal,  true);                              off += 2;

    if (off !== PAYLOAD_END) {
      if (!this.#packDriftLogged) {
        this.#packDriftLogged = true;
        console.error(`[Kodec] KPN pack drift: off=${off}, expected=${PAYLOAD_END}`);
        this.#dispatch('error', { code: 'kpn-pack-drift', off, expected: PAYLOAD_END });
      }
      return null;
    }

    off = FRAME_SIZE - 4;

    dv.setUint32(off, _crc32(buf, 0, FRAME_SIZE - 4), true);

    return buf;
  }
}
