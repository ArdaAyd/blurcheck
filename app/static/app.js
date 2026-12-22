import { extract, movement, predict, toGray, withoutShake } from "./blur.js";

const $ = (id) => document.getElementById(id);
const model = await (await fetch(new URL("./model.json", import.meta.url))).json();

const TEXT = {
  sharp: { word: "Sharp", tone: "good", advice: "Good to go. Text in this photo should be readable." },
  defocus: { word: "Out of focus", tone: "warn", advice: "Tap your subject on the screen to focus, then take it again." },
  motion: { word: "Camera shake", tone: "warn", advice: "Hold your phone with both hands, then take it again. The arrow shows which way it moved." },
  unsure: { word: "Hard to tell", tone: "wait", advice: "Get a little closer to your subject, then take it again." },
};
const LIVE = { sharp: "Sharp", defocus: "Out of focus", motion: "Hold still", unsure: "Looking…", flat: "Point it at something" };
const LABELS = ["sharp", "defocus", "motion"];

const best = (p) => LABELS.reduce((a, b) => (p[b] > p[a] ? b : a));
const verdict = (p) => (p[best(p)] >= model.min_confidence ? best(p) : "unsure");
const percent = (p) => (p > 0.99 ? "over 99%" : p < 0.01 ? "under 1%" : `${Math.round(p * 100)}%`);
const make = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};

/* ---------- moving between screens ---------- */
let view = "home";
function show(next) {
  if (view === "camera" && next !== "camera") stopCamera();
  if (view === "home" && next !== "home") history.pushState({}, "");      // so that "back" returns to the start
  view = next;
  document.querySelectorAll("[data-for]").forEach((s) => { s.hidden = s.dataset.for !== next; });
  scrollTo({ top: 0, behavior: "instant" });
}
addEventListener("popstate", () => { if (view !== "home") { view = view === "camera" ? (stopCamera(), "home") : "home"; show("home"); } });

/* ---------- one photo, judged by the server ---------- */
let request = 0, url = null;
async function checkOne(file, { fromMany = false, still = false } = {}) {
  const id = ++request;
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  $("photo").src = url;
  $("arrow").toggleAttribute("hidden", true);
  $("why").hidden = true;
  $("why").open = false;
  $("back-to-many").hidden = !fromMany;
  $("again").hidden = fromMany;
  $("frame").classList.add("busy");
  say({ word: "Checking…", tone: "wait", advice: "" });
  show("result");
  try {
    const form = new FormData();
    form.append("photo", file, file.name || "photo.jpg");
    if (still) form.append("still", "1");                                // the live camera saw that nothing moved
    const reply = await fetch("/api/check", { method: "POST", body: form });
    const r = await reply.json().catch(() => ({ error: "The server gave an unexpected answer. Try again in a moment." }));
    if (id !== request) return;                                          // another photo was picked meanwhile
    if (!reply.ok) throw new Error(r.error);
    present(r);
  } catch (e) {
    if (id !== request) return;
    say({ word: "That didn't work", tone: "wait", advice: e instanceof TypeError ? "We couldn't reach the server. Check your connection and try again." : e.message });
  } finally {
    if (id === request) $("frame").classList.remove("busy");
  }
}

function say({ word, tone, advice }, from = "") {
  $("word").textContent = word;
  $("advice").textContent = advice;
  $("mark").setAttribute("href", tone === "good" ? "#i-check" : "#i-retake");
  $("verdict").dataset.tone = tone;
  $("verdict").dataset.from = from;
}

function present(r) {
  if (!r.probabilities) {                                                // too small or almost empty
    say({ ...TEXT.unsure, advice: r.reasons[0] });
    return;
  }
  say(TEXT[r.label], r.label);
  $("arrow").toggleAttribute("hidden", r.label !== "motion");
  $("arrow").style.rotate = `${Math.round(r.shake_angle)}deg`;
  $("reasons").textContent = r.reasons.join(" ");
  $("bars").replaceChildren(...LABELS.flatMap((l) => {
    const name = l === r.closest ? "top-one" : "", bar = make("i", { className: name });
    bar.style.setProperty("--p", `${r.probabilities[l] * 100}%`);
    return [make("span", { className: name, textContent: TEXT[l].word }), bar, make("output", { className: name, textContent: percent(r.probabilities[l]) })];
  }));
  $("why").hidden = false;
  $("why").open = "openWhy" in document.documentElement.dataset;
}

/* ---------- several photos, judged on this device ---------- */
const canvas = document.createElement("canvas");
const pen = canvas.getContext("2d", { willReadFrequently: true });
const breathe = () => new Promise((r) => setTimeout(r));
let batch = 0, items = [], filter = "all";

async function checkMany(files) {
  const id = ++batch;
  items = [];
  filter = "all";
  let failed = 0;
  $("tiles").replaceChildren();
  $("filters").replaceChildren();
  show("many");
  for (const [i, file] of files.entries()) {
    $("many-title").textContent = `Checking ${i + 1} of ${files.length}`;
    await breathe();
    if (id !== batch) return;
    let bitmap;
    try { bitmap = await createImageBitmap(file); } catch { failed++; continue; }
    const shrink = Math.max(bitmap.width, bitmap.height) > 4096 ? 0.5 : 1;   // phones limit canvas size
    canvas.width = Math.round(bitmap.width * shrink);
    canvas.height = Math.round(bitmap.height * shrink);
    pen.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const pixels = pen.getImageData(0, 0, canvas.width, canvas.height);
    const measured = extract(pixels.data, canvas.width, canvas.height, model);
    const label = measured.contrast < 4 ? "unsure" : verdict(predict(measured, model));
    const thumb = make("canvas", { width: 420, height: 315 }), fit = Math.max(420 / bitmap.width, 315 / bitmap.height);
    thumb.getContext("2d").drawImage(bitmap, (420 - bitmap.width * fit) / 2, (315 - bitmap.height * fit) / 2, bitmap.width * fit, bitmap.height * fit);
    bitmap.close();
    const tile = make("button", { onclick: () => checkOne(file, { fromMany: true }) }, thumb, make("b", { textContent: TEXT[label].word }), make("small", { textContent: file.name, title: file.name }));
    tile.dataset.tone = TEXT[label].tone;
    $("tiles").append(tile);
    items.push({ tile, blurry: label === "defocus" || label === "motion", sharp: label === "sharp" });
  }
  const blurry = items.filter((i) => i.blurry).length;
  $("many-title").textContent = !items.length ? "We couldn't open those files"
    : (blurry === 0 ? "None of your photos are blurry" : blurry === items.length ? "All of your photos are blurry" : `${blurry} of ${items.length} photos ${blurry === 1 ? "is" : "are"} blurry`)
    + (failed ? `, ${failed} couldn't be opened` : "");
  drawFilters();
}

function drawFilters() {
  const options = { all: ["All", () => true], blurry: ["Blurry", (i) => i.blurry], sharp: ["Sharp", (i) => i.sharp] };
  $("filters").hidden = items.length < 2;
  $("filters").replaceChildren(...Object.entries(options).map(([key, [name]]) => {
    const b = make("button", { textContent: name, onclick: () => { filter = key; drawFilters(); } });
    b.setAttribute("aria-pressed", key === filter);
    return b;
  }));
  items.forEach((i) => { i.tile.hidden = !options[filter][1](i); });
}

/* ---------- choosing and dropping photos ---------- */
function take(files) {
  const photos = [...files].filter((f) => f.type.startsWith("image/"));
  if (photos.length === 1) checkOne(photos[0]);
  else if (photos.length) checkMany(photos);
}
for (const id of ["files", "more-files"]) {
  $(id).addEventListener("change", (e) => { const f = [...e.target.files]; e.target.value = ""; take(f); });
}
addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", (e) => { e.preventDefault(); $("drop").classList.remove("over"); take(e.dataTransfer.files); });
$("again").addEventListener("click", () => show("home"));
$("back-to-many").addEventListener("click", () => show("many"));

async function tryExample(button) {
  const blob = await (await fetch(button.dataset.src)).blob();
  checkOne(new File([blob], `${button.dataset.example}.jpg`, { type: "image/jpeg" }));
}
document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => tryExample(b)));

/* ---------- live camera, judged on this device ---------- */
// A single frame can't tell real shake from a soft picture, for example in dim light. Two frames can: shake
// means that the picture moved. Below this speed (share of the frame's width per second) a 1/30 s exposure
// smears less than the model can notice, so the camera counts as still.
const STILL = 0.06;
const HINT = {
  wait: "Hold still and the photo takes itself as soon as the picture is sharp.",
  stuck: "Not getting sharp? Add some light or move back a little. The button takes the photo anyway.",
};
const video = $("video");
let stream = null, smooth = null, steady = 0, undecided = 0, speed = 0, notStuckAt = 0;

const write = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
function liveWord(text, tone) {
  write("live-word", text);
  $("live-word").dataset.tone = tone;
}

async function startCamera() {
  show("camera");
  liveWord("Starting the camera", "wait");
  write("live-hint", HINT.wait);
  if (!navigator.mediaDevices?.getUserMedia) {
    liveWord("The camera needs a secure (https) address", "wait");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
  } catch {
    liveWord("Allow camera access to continue", "wait");
    return;
  }
  if (view !== "camera") { stopCamera(); return; }                       // closed while waiting for permission
  video.srcObject = stream;
  await video.play();
  smooth = null;
  steady = undecided = 0;
  speed = 0.2;                                                           // counts as moving until the frames show otherwise
  notStuckAt = performance.now();
  look();
}

function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}

/** Waits for the next camera frame. Returns its time in seconds, its pixels and a tiny gray copy. */
async function nextFrame() {
  const at = await new Promise((done) => (video.requestVideoFrameCallback
    ? video.requestVideoFrameCallback((_, frame) => done(frame.mediaTime))
    : setTimeout(() => done(performance.now() / 1000), 40)));
  const w = canvas.width = video.videoWidth, h = canvas.height = video.videoHeight;
  pen.drawImage(video, 0, 0);
  const pixels = pen.getImageData(0, 0, w, h).data;
  return { at, w, h, pixels, tiny: toGray(pixels, w, h, 128) };
}

async function look() {
  const mine = stream;
  while (stream === mine) {
    const before = await nextFrame();
    if (stream !== mine) return;
    const { at, w, h, pixels, tiny } = await nextFrame();                // two frames in a row show the movement
    if (stream !== mine) return;
    const start = performance.now();
    if (before.w === w && before.h === h) {
      const seconds = at > before.at ? at - before.at : 1 / 30;
      // The hand slows down whenever it changes direction, so a high speed fades out over a few looks
      speed = Math.max(0.7 * speed, movement(before.tiny, tiny) / tiny.w / seconds);
    }
    const measured = extract(pixels, w, h, model), now = predict(measured, model);
    // A running average keeps the word from flickering
    smooth = smooth ? Object.fromEntries(LABELS.map((l) => [l, 0.6 * smooth[l] + 0.4 * now[l]])) : now;
    const still = speed < STILL, flat = measured.contrast < 4;
    const label = flat ? "flat" : verdict(still ? withoutShake(smooth) : smooth);
    undecided = label === "unsure" ? undecided + 1 : 0;
    if (!undecided || undecided > 5) liveWord(LIVE[label], TEXT[label]?.tone ?? "wait");
    if (label === "sharp" || flat || !still) notStuckAt = start;
    write("live-hint", start - notStuckAt > 3000 ? HINT.stuck : HINT.wait);
    Object.assign(video.dataset, { ms: (performance.now() - start).toFixed(1), speed: speed.toFixed(3) });   // for debugging
    steady = label === "sharp" && still ? steady + 1 : 0;
    if (steady >= 10) { snap(); return; }
    await new Promise((done) => setTimeout(done, 40));
  }
}

function snap() {
  if (!stream || !video.videoWidth) return;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  pen.drawImage(video, 0, 0);
  const still = speed < STILL;
  canvas.toBlob((b) => checkOne(new File([b], "camera.jpg", { type: "image/jpeg" }), { still }), "image/jpeg", 0.93);
}
$("open-camera").addEventListener("click", startCamera);
$("shutter").addEventListener("click", snap);
$("close-camera").addEventListener("click", () => show("home"));
document.addEventListener("visibilitychange", () => { if (document.hidden && view === "camera") show("home"); });

// Links such as /?example=motion open with an example
const wanted = new URLSearchParams(location.search).get("example");
const button = [...document.querySelectorAll("[data-example]")].find((b) => b.dataset.example === wanted);
if (location.hash === "#why") document.documentElement.dataset.openWhy = "";
if (button) tryExample(button);
