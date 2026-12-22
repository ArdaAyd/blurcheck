// The browser version of blurcheck/features.py. The live camera and the many-photos view use it,
// so those photos are judged on the device itself. tests/test_js.py checks that it gives the
// same numbers as Python.

const EPS = 1e-6;
const ANGLES = Array.from({ length: 12 }, (_, i) => (i * 15 * Math.PI) / 180);
const mirror = (i, n) => (n === 1 ? 0 : i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);   // how OpenCV handles borders

/** RGBA pixels to grayscale, shrunk by a whole factor. Never enlarges. */
export function toGray(rgba, w, h, maxSide) {
  const factor = Math.max(1, Math.ceil(Math.max(w, h) / maxSide));
  const outW = Math.floor(w / factor), outH = Math.floor(h / factor), area = factor * factor;
  const gray = new Float32Array(outW * outH);
  for (let r = 0; r < outH; r++) {
    for (let c = 0; c < outW; c++) {
      let t = 0;
      for (let i = 0; i < factor; i++) {
        let p = ((r * factor + i) * w + c * factor) * 4;
        for (let j = 0; j < factor; j++, p += 4) {
          t += (rgba[p] * 9798 + rgba[p + 1] * 19235 + rgba[p + 2] * 3735 + 16384) >> 15;
        }
      }
      gray[r * outW + c] = Math.round(t / area);
    }
  }
  return { v: gray, w: outW, h: outH };
}

function gaussianKernel(sigma) {
  const half = Math.round(sigma * 4);                                  // same length as OpenCV: 8*sigma+1
  const k = Float64Array.from({ length: half + 1 }, (_, i) => Math.exp((-i * i) / (2 * sigma * sigma)));
  const sum = k.reduce((a, b) => a + b, 0) * 2 - k[0];
  return k.map((x) => x / sum);
}

/** Adds a mirrored border of p pixels, so the inner loops need no border checks. */
function withBorder({ v, w, h }, p) {
  const W = w + 2 * p, H = h + 2 * p, c = new Float32Array(W * H);
  for (let r = 0; r < h; r++) {
    const o = (r + p) * W + p, k = r * w;
    c.set(v.subarray(k, k + w), o);
    for (let i = 1; i <= p; i++) {
      c[o - i] = v[k + mirror(-i, w)];
      c[o + w - 1 + i] = v[k + mirror(w - 1 + i, w)];
    }
  }
  for (let i = 1; i <= p; i++) {
    c.copyWithin((p - i) * W, (p + mirror(-i, h)) * W, (p + mirror(-i, h) + 1) * W);
    c.copyWithin((p + h - 1 + i) * W, (p + mirror(h - 1 + i, h)) * W, (p + mirror(h - 1 + i, h) + 1) * W);
  }
  return { c, W, origin: p * W + p };
}

/** Gaussian blur, vertical then horizontal. Works row by row, which keeps it fast. */
function gauss({ v, w, h }, sigma) {
  const k = gaussianKernel(sigma), n = k.length - 1, out = new Float32Array(v.length);
  const padded = new Float32Array(w + 2 * n), middle = padded.subarray(n, n + w);
  for (let r = 0; r < h; r++) {
    const b = r * w;
    for (let c = 0; c < w; c++) middle[c] = k[0] * v[b + c];
    for (let i = 1; i <= n; i++) {
      const u = mirror(r - i, h) * w, a = mirror(r + i, h) * w, ki = k[i];
      for (let c = 0; c < w; c++) middle[c] += ki * (v[u + c] + v[a + c]);
    }
    for (let i = 1; i <= n; i++) {
      padded[n - i] = middle[mirror(-i, w)];
      padded[n + w - 1 + i] = middle[mirror(w - 1 + i, w)];
    }
    for (let c = 0; c < w; c++) out[b + c] = k[0] * padded[c + n];
    for (let i = 1; i <= n; i++) {
      const ki = k[i];
      for (let c = 0; c < w; c++) out[b + c] += ki * (padded[c + n - i] + padded[c + n + i]);
    }
  }
  return { v: out, w, h };
}

function meanSquareDifference(a, b) {
  const p = a.v, q = b.v;
  let t = 0;
  for (let i = 0; i < p.length; i++) { const d = p[i] - q[i]; t += d * d; }
  return t / p.length;
}

/** How many squares fit, and how big they are. */
function grid(w, h, block) {
  return { cols: Math.max(1, Math.floor(w / block)), rows: Math.max(1, Math.floor(h / block)), blockW: Math.min(block, w), blockH: Math.min(block, h) };
}

function percentile(values, p) {
  const s = Float64Array.from(values).sort(), k = ((s.length - 1) * p) / 100, a = Math.floor(k);
  return s[a] + (s[Math.min(a + 1, s.length - 1)] - s[a]) * (k - a);
}

function sharpestRegion(gray, block) {
  const { cols, rows, blockW, blockH } = grid(gray.w, gray.h, block), { c, W, origin } = withBorder(gray, 1), variances = [], n = blockW * blockH;
  for (let br = 0; br < rows; br++) {
    for (let bc = 0; bc < cols; bc++) {
      let t = 0, k = 0;
      for (let r = 0; r < blockH; r++) {
        let o = origin + (br * blockH + r) * W + bc * blockW;
        for (const end = o + blockW; o < end; o++) {
          const l = c[o - 1] + c[o + 1] + c[o - W] + c[o + W] - 4 * c[o];
          t += l; k += l * l;
        }
      }
      variances.push(k / n - (t / n) ** 2);
    }
  }
  return percentile(variances, 90);
}

/** Crete-Roffet et al. (2007): how little is lost when the photo is blurred again. */
function reblur(gray) {
  const { w, h } = gray, { c, W, origin } = withBorder(gray, 5);
  const along = (step, rows, cols) => {
    let before = 0, lost = 0;
    for (let r = 0; r < rows; r++) {
      let o = origin + r * W;
      for (const end = o + cols; o < end; o++) {
        const change = Math.abs(c[o + step] - c[o]);
        const blurred = Math.abs(c[o + 5 * step] - c[o - 4 * step]) / 9;   // difference of two neighbouring 9-pixel means
        before += change;
        if (change > blurred) lost += change - blurred;
      }
    }
    return 1 - lost / (before + EPS);
  };
  return Math.max(along(1, h, w - 1), along(W, h - 1, w));
}

function directionalEnergy(gray, block) {
  const { cols, rows, blockW, blockH } = grid(gray.w, gray.h, block), { c, W, origin } = withBorder(gray, 1), squares = [], n = blockW * blockH * 64;
  for (let br = 0; br < rows; br++) {
    for (let bc = 0; bc < cols; bc++) {
      let xx = 0, xy = 0, yy = 0;
      for (let r = 0; r < blockH; r++) {
        let o = origin + (br * blockH + r) * W + bc * blockW;
        for (const end = o + blockW; o < end; o++) {
          const a = c[o + W + 1] - c[o - W - 1], b = c[o - W + 1] - c[o + W - 1];
          const gx = a + b + 2 * (c[o + 1] - c[o - 1]), gy = a - b + 2 * (c[o + W] - c[o - W]);
          xx += gx * gx; xy += gx * gy; yy += gy * gy;
        }
      }
      squares.push([xx / n, xy / n, yy / n]);
    }
  }
  return squares;
}

function directionAgreement(fine, coarse, block) {
  const a = directionalEnergy(fine, block), b = directionalEnergy(coarse, block);
  let re = 0, im = 0, sum = 0;
  for (let i = 0; i < a.length; i++) {
    let least = Infinity, most = -Infinity, along = 0;
    for (const t of ANGLES) {
      const c = Math.cos(t), s = Math.sin(t), e = (k) => k[0] * c * c + 2 * k[1] * c * s + k[2] * s * s;
      const kept = e(a[i]) / (e(b[i]) + 0.05);
      if (kept < least) { least = kept; along = t; }
      if (kept > most) most = kept;
    }
    const weight = (1 - least / (most + EPS)) * Math.sqrt(b[i][0] + b[i][2]);
    re += weight * Math.cos(2 * along); im += weight * Math.sin(2 * along); sum += weight;
  }
  const angle = ((Math.atan2(im, re) * 90) / Math.PI + 180) % 180;
  return [Math.hypot(re, im) / (sum + EPS), angle];
}

/** The 4 numbers the model uses, from RGBA pixels. */
export function extract(rgba, w, h, { max_side = 512, block = 64 } = {}) {
  const gray = toGray(rgba, w, h, max_side);
  const s1 = gauss(gray, 1), s2 = gauss(gray, 2), s4 = gauss(gray, 4);
  const [agreement, angle] = directionAgreement(s1, s4, block);
  let average = 0, squares = 0;
  for (const p of gray.v) { average += p; squares += p * p; }
  average /= gray.v.length;
  return {
    sharpest_region: Math.log(sharpestRegion(gray, block) + 1e-2),
    fine_detail: Math.log(meanSquareDifference(gray, s1) / (meanSquareDifference(s1, s2) + EPS) + 1e-2),
    reblur: reblur(gray),
    direction_agreement: agreement,
    shake_angle: angle,
    contrast: Math.sqrt(Math.max(0, squares / gray.v.length - average * average)),
  };
}

/**
 * How far did the picture move between two frames, in pixels of the (small) gray images?
 * Where brightness changes quickly from pixel to pixel, even a small shift makes a big difference,
 * so the difference between the frames is divided by the steepness of the picture.
 */
export function movement(before, now) {
  const { v, w, h } = now, u = before.v;
  let mean = 0, difference = 0, steepness = 0;
  for (let i = 0; i < v.length; i++) mean += (v[i] - u[i]) / v.length;   // the camera got brighter or darker, not moved
  for (let r = 0; r < h - 1; r++) {
    for (let c = 0, i = r * w; c < w - 1; c++, i++) {
      const x = v[i + 1] - v[i], y = v[i + w] - v[i];
      difference += (v[i] - u[i] - mean) ** 2;
      steepness += x * x + y * y;
    }
  }
  return Math.sqrt((2 * difference) / (steepness + EPS));
}

/** Logistic regression: scale, multiply by the weights, softmax. This is the whole model. */
export function predict(measured, model) {
  const z = model.features.map((o, i) => (measured[o] - model.mean[i]) / model.scale[i]);
  const score = model.weights.map((w, k) => w.reduce((t, wi, i) => t + wi * z[i], model.bias[k]));
  const largest = Math.max(...score), powers = score.map((p) => Math.exp(p - largest)), total = powers.reduce((a, b) => a + b, 0);
  return Object.fromEntries(model.labels.map((s, i) => [s, powers[i] / total]));
}

/** For a camera that did not move: camera shake is ruled out, and the other two share its probability. */
export function withoutShake({ sharp, defocus }) {
  const rest = sharp + defocus || 1;
  return { sharp: sharp / rest, defocus: defocus / rest, motion: 0 };
}
