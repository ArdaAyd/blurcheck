// Runs app/static/blur.js on the raw pixels that tests/test_js.py wrote, and prints the results.
import fs from "node:fs";
import { extract, predict } from "../app/static/blur.js";

const folder = process.argv[2];
const model = JSON.parse(fs.readFileSync(new URL("../app/static/model.json", import.meta.url)));
const results = JSON.parse(fs.readFileSync(`${folder}/expected.json`)).map(({ name, w, h }) => {
  const features = extract(new Uint8ClampedArray(fs.readFileSync(`${folder}/${name}.rgba`)), w, h, model);
  return { features, probabilities: predict(features, model) };
});
console.log(JSON.stringify(results));
