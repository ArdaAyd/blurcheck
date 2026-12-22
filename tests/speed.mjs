// How long does one live camera frame take?  Usage: node tests/speed.mjs
import fs from "node:fs";
import { extract, predict } from "../app/static/blur.js";

const model = JSON.parse(fs.readFileSync(new URL("../app/static/model.json", import.meta.url)));
for (const [w, h] of [[640, 480], [1280, 720], [1920, 1080]]) {
  const rgba = new Uint8ClampedArray(w * h * 4).map((_, i) => (Math.sin(i / 97) * 60 + ((i * 2654435761) >>> 24) / 4 + 90) | 0);
  const times = [], end = performance.now() + 4000;
  while (performance.now() < end) {
    const start = performance.now();
    predict(extract(rgba, w, h, model), model);
    times.push(performance.now() - start);
  }
  times.sort((a, b) => a - b);
  console.log(`${w}x${h}: median ${times[times.length >> 1].toFixed(1)} ms (${times.length} runs)`);
}
