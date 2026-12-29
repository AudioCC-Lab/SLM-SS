// WavTokenizer + Vocos, single codebook, 75 tokens/s and 24 kHz output.
// Follows backend/wavtokenizer_runtime.py (MIT; see THIRD_PARTY_NOTICES).
// All activations are [time, channel]. Convolutions use zero padding.

const D = 768;
const FFT = 1280;
const HOP = 320;
const BINS = FFT / 2 + 1;

const gather = `
@group(0) @binding(0) var<storage, read> ids:array<u32>;
@group(0) @binding(1) var<storage, read> codebook:array<f32>;
@group(0) @binding(2) var<storage, read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
  let t = gid.x / 512u;
  y[gid.x] = codebook[ids[t] * 512u + gid.x % 512u];
}`;

const paddedWindows = `
@group(0) @binding(0) var<storage, read> x:array<f32>;
@group(0) @binding(1) var<storage, read_write> y:array<f32>;
@group(0) @binding(2) var<storage, read> p:array<u32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
  let t = gid.y;
  let stride = p[1] * p[2];
  let idx = t * stride + gid.x;
  let source = t + (idx % stride) / p[1] - p[2] / 2u;
  var v = 0.0;
  if (source < p[0]) { v = x[source * p[1] + idx % p[1]]; }
  y[idx] = v;
}`;

// One workgroup per channel group. A group spans 24 channels in every frame.
const groupNormCode = `
@group(0) @binding(0) var<storage, read> x:array<f32>;
@group(0) @binding(1) var<storage, read> gamma:array<f32>;
@group(0) @binding(2) var<storage, read> bias:array<f32>;
@group(0) @binding(3) var<storage, read_write> y:array<f32>;
@group(0) @binding(4) var<storage, read> p:array<u32>;
var<workgroup> partials:array<f32,128>;

fn reduceSum(lane:u32, value:f32) -> f32 {
  partials[lane] = value;
  workgroupBarrier();
  for (var s=64u; s>0u; s>>=1u) {
    if (lane < s) { partials[lane] += partials[lane + s]; }
    workgroupBarrier();
  }
  let result = partials[0];
  workgroupBarrier();
  return result;
}

fn offset(i:u32, group:u32) -> u32 {
  return i / 24u * 768u + group * 24u + i % 24u;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) wg:vec3<u32>) {
  let n = p[0] * 24u;
  var sum = 0.0;
  for (var i=lane; i<n; i+=128u) { sum += x[offset(i,wg.x)]; }
  let mean = reduceSum(lane,sum) / f32(n);
  var sq = 0.0;
  for (var i=lane; i<n; i+=128u) {
    let d = x[offset(i,wg.x)] - mean;
    sq += d * d;
  }
  let inv = inverseSqrt(reduceSum(lane,sq)/f32(n) + 1e-6);
  for (var i=lane; i<n; i+=128u) {
    let idx = offset(i,wg.x);
    let c = idx % 768u;
    let v = (x[idx]-mean) * inv * gamma[c] + bias[c];
    y[idx] = select(v, v / (1.0 + exp(-v)), p[1] != 0u);
  }
}`;

// The codec's attention is a single 768-dimensional head. QK^T and AV
// both use a small shared-memory tile, including partial end tiles.
function attentionProduct(qk) {
  return `
@group(0) @binding(0) var<storage, read> a:array<f32>;
@group(0) @binding(1) var<storage, read> b:array<f32>;
@group(0) @binding(2) var<storage, read_write> y:array<f32>;
@group(0) @binding(3) var<storage, read> p:array<u32>;
var<workgroup> aa:array<f32,256>;
var<workgroup> bb:array<f32,256>;
@compute @workgroup_size(16,16)
fn main(@builtin(local_invocation_id) lid:vec3<u32>, @builtin(global_invocation_id) gid:vec3<u32>) {
  let m = p[0];
  let k = ${qk ? "768u" : "m"};
  let n = ${qk ? "m" : "768u"};
  let r = gid.y;
  let c = gid.x;
  let idx = lid.y * 16u + lid.x;
  var accum = 0.0;
  for (var j=0u; j<k; j+=16u) {
    let u = j + lid.x;
    let v = j + lid.y;
    var av = 0.0;
    var bv = 0.0;
    if (r<m && u<k) { av = a[r*k + u]; }
    if (c<n && v<k) { bv = b[${qk ? "c*k + v" : "v*n + c"}]; }
    aa[idx] = av;
    bb[idx] = bv;
    workgroupBarrier();
    for (var s=0u; s<16u; s++) {
      accum += aa[lid.y * 16u + s] * bb[s * 16u + lid.x];
    }
    workgroupBarrier();
  }
  if (r<m && c<n) { y[r*n+c] = accum ${qk ? "* inverseSqrt(768.0)" : ""}; }
}`;
}

const softmax = `
@group(0) @binding(0) var<storage, read_write> x:array<f32>;
@group(0) @binding(1) var<storage, read> p:array<u32>;
var<workgroup> tmp:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) wg:vec3<u32>) {
  let n = p[0];
  let start = wg.x*n;
  var mx = -3.4e38;
  for (var i=lane; i<n; i+=128u) { mx = max(mx,x[start+i]); }
  tmp[lane] = mx;
  workgroupBarrier();
  for (var s=64u; s>0u; s>>=1u) {
    if (lane < s) { tmp[lane] = max(tmp[lane],tmp[lane+s]); }
    workgroupBarrier();
  }
  mx = tmp[0];
  workgroupBarrier();
  var total = 0.0;
  for (var i=lane; i<n; i+=128u) {
    let v = exp(x[start+i]-mx);
    total += v;
    x[start+i] = v;
  }
  tmp[lane] = total;
  workgroupBarrier();
  for (var s=64u; s>0u; s>>=1u) {
    if (lane < s) { tmp[lane] += tmp[lane+s]; }
    workgroupBarrier();
  }
  for (var i=lane; i<n; i+=128u) { x[start+i] /= tmp[0]; }
}`;

const depthwise = `
@group(0) @binding(0) var<storage, read> x:array<f32>;
@group(0) @binding(1) var<storage, read> w:array<f32>;
@group(0) @binding(2) var<storage, read> bias:array<f32>;
@group(0) @binding(3) var<storage, read_write> y:array<f32>;
@group(0) @binding(4) var<storage, read> p:array<u32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
  let c = gid.x % 768u;
  let t = gid.x / 768u;
  var v = bias[c];
  for (var j=0u; j<7u; j++) {
    let s = t+j-3u;
    if (s<p[0]) { v += x[s * 768u + c] * w[j * 768u + c]; }
  }
  y[gid.x] = v;
}`;

const layerScale = `
@group(0) @binding(0) var<storage, read> x:array<f32>;
@group(0) @binding(1) var<storage, read> gamma:array<f32>;
@group(0) @binding(2) var<storage, read_write> skip:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
  skip[gid.x] += x[gid.x] * gamma[gid.x % 768u];
}`;

// Resolve a 1280-point real inverse FFT into five 256-point complex transforms.
// For k = 5j + r, exp(2πikn/1280) = exp(2πijn/256) exp(2πirn/1280).
const reverse = Uint16Array.from({ length: 256 }, (_, i) => {
  let j = 0;
  for (let s = 0; s < 8; ++s) {
    j = j * 2 + (i & 1);
    i >>>= 1;
  }
  return j;
});
const cos = Float64Array.from({ length: FFT }, (_, i) => Math.cos(2 * Math.PI * i / FFT));
const sin = Float64Array.from({ length: FFT }, (_, i) => Math.sin(2 * Math.PI * i / FFT));
const hann = cos.map(c => 0.5 - 0.5 * c);

export function inverseStft(spectrum) {
  const T = spectrum.length / (BINS * 2);
  if (!Number.isInteger(T) || T < 1) throw new Error("无效的语音频谱。");
  const out = new Float32Array(T * HOP);
  const envelope = new Float32Array(out.length);
  const re = new Float64Array(FFT);
  const im = new Float64Array(FFT);
  for (let t = 0; t < T; t++) {
    const base = t * BINS * 2;
    for (let k = 0; k < BINS; ++k) {
      const mag = Math.min(100, Math.exp(spectrum[base + k]));
      const phase = spectrum[base + BINS + k];
      const i = (k % 5) * 256 + reverse[Math.floor(k / 5)];
      re[i] = mag * Math.cos(phase);
      if (k === 0 || k === BINS - 1) {
        im[i] = 0;
      } else {
        im[i] = mag * Math.sin(phase);
        const mirror = FFT - k;
        const j = (mirror % 5) * 256 + reverse[Math.floor(mirror / 5)];
        re[j] = re[i];
        im[j] = -im[i];
      }
    }
    for (let size = 2; size <= 256; size *= 2) {
      const half = size / 2;
      const step = FFT / size;
      for (let start = 0; start < FFT; start += size) {
        for (let j = 0; j < half; ++j) {
          const k = j * step, a = start + j, b = a + half;
          const vr = re[b] * cos[k] - im[b] * sin[k];
          const vi = re[b] * sin[k] + im[b] * cos[k];
          re[b] = re[a] - vr;
          im[b] = im[a] - vi;
          re[a] += vr;
          im[a] += vi;
        }
      }
    }
    const off = t * HOP - (FFT - HOP) / 2;
    for (let n = Math.max(0, -off); n < Math.min(FFT, out.length - off); ++n) {
      let sum = re[n & 255];
      for (let r = 1; r < 5; ++r) {
        const j = r * 256 + (n & 255);
        const k = (r * n) % FFT;
        sum += re[j] * cos[k] - im[j] * sin[k];
      }
      out[off + n] += (sum / FFT) * hann[n];
      envelope[off + n] += hann[n] * hann[n];
    }
  }
  for (let i = 0; i < out.length; ++i) {
    out[i] /= envelope[i];
    if (!Number.isFinite(out[i])) throw new Error("重建音频包含非有限数值。");
  }
  return out;
}

export async function decodeAudio(g, tokens) {
  const T = tokens.length;
  if (!T || T > 5500 || tokens.some(v => !Number.isInteger(v) || v < 0 || v >= 4096)) {
    throw new Error("WavTokenizer 收到无效的语音编码。");
  }
  const n = T * D;
  const w = name => g.w("c." + name);
  const affine = (x, name, k = D, size = D, act = "", residual = null) =>
    g.linear(x, w(name + ".weight"), w(name + ".bias"), T, k, size, act, residual);
  const norm = (x, name, eps = 1e-6) =>
    g.norm(x, w(name + ".weight"), w(name + ".bias"), T, D, eps);
  const gn = (x, name, silu = true) => {
    const y = g.buf(n);
    g.run("codec-gn", groupNormCode, [x, w(name + ".weight"), w(name + ".bias"), y],
      32, 1, 1, [T, Number(silu)]);
    return y;
  };
  const conv = (x, name, channels, taps, residual = null) => {
    const k = channels * taps;
    const windows = g.buf(T * k);
    g.run("codec-win", paddedWindows, [x, windows], k / 128, T, 1, [T, channels, taps]);
    const y = affine(windows, name, k, D, "", residual);
    g.free(windows);
    return y;
  };
  const ids = g.upload(Uint32Array.from(tokens));
  const features = g.buf(T * 512);
  g.run("codec-gather", gather, [ids, w("codebook"), features], T * 4);
  let x = conv(features, "embed", 512, 7);
  g.free(ids, features);
  g.flush();

  for (let i = 0; i < 5; ++i) {
    const name = "pos." + i;
    const skip = x;
    if (i === 2) {
      const h = gn(x, name + ".norm", false);
      const q = affine(h, name + ".q");
      const k = affine(h, name + ".k");
      const v = affine(h, name + ".v");
      const scores = g.buf(T * T);
      const mixed = g.buf(n);
      const tiles = Math.ceil(T / 16);
      g.run("codec-qk", attentionProduct(true), [q,k,scores], tiles, tiles, 1, [T]);
      g.run("codec-softmax", softmax, [scores], T, 1, 1, [T]);
      g.run("codec-av", attentionProduct(false), [scores,v,mixed], D / 16, tiles, 1, [T]);
      x = affine(mixed, name + ".proj_out", D, D, "", skip);
      g.free(skip, h, q, k, v, scores, mixed);
    } else {
      const a = gn(x, name + ".norm1");
      const b = conv(a, name + ".conv1", D, 3);
      const c = gn(b, name + ".norm2");
      x = conv(c, name + ".conv2", D, 3, skip);
      g.free(skip, a, b, c);
    }
    g.flush();
  }
  const h = gn(x, "pos.5", false);
  g.free(x);
  x = norm(h, "norm");
  g.free(h);
  for (let i = 0; i < 12; ++i) {
    const name = "convnext." + i;
    const a = g.buf(n);
    g.run("codec-dw", depthwise, [x, w(name + ".dw.weight"), w(name + ".dw.bias"), a],
      n / 128, 1, 1, [T]);
    const b = norm(a, name + ".norm");
    const c = affine(b, name + ".pw1", D, 2304, "gelu");
    const y = affine(c, name + ".pw2", 2304);
    g.run("codec-ls", layerScale, [y, w(name + ".gamma"), x], n / 128);
    g.free(a, b, c, y);
    g.flush();
  }
  const normalized = norm(x, "final", 1e-5);
  const spectrum = affine(normalized, "head", D, 2 * BINS);
  g.free(x, normalized);
  try {
    return inverseStft(await g.read(spectrum, T * 2 * BINS));
  } finally {
    g.free(spectrum);
    g.flush();
  }
}
