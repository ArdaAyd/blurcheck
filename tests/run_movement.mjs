// How far did each frame move from the first one? Runs the live camera's measure on frames written by tests/test_js.py.
import fs from "node:fs";
import { movement, toGray } from "../app/static/blur.js";

const [folder, w, h, ...names] = process.argv.slice(2);
const load = (name) => toGray(new Uint8ClampedArray(fs.readFileSync(`${folder}/${name}.rgba`)), +w, +h, 128);
const first = load(names[0]);
console.log(JSON.stringify(Object.fromEntries(names.map((n) => [n, (movement(first, load(n)) / first.w) * w]))));
