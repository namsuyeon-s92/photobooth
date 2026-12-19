import {
  FilesetResolver,
  FaceLandmarker,
  HandLandmarker,
  ImageSegmenter,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const FACE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const HAND_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const SEG_MODEL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";

const $ = (s) => document.querySelector(s);
const video = $("#video");
const stage = $("#stage");
const win = $(".window");
const mainCanvas = $("#main");
const mctx = mainCanvas.getContext("2d");
const gridEl = $("#grid");
const statusEl = $("#status");
const shutterBtn = $("#shutter");
const effectsBtn = $("#effectsBtn");
const stripEl = $("#strip");
const viewerImg = $("#viewerImg");
const countdownEl = $("#countdown");
const flashEl = $("#flash");

/* ================= 효과 목록 (3×3, 가운데는 기본) ================= */
const EFFECTS = [
  { name: "별빛 산타", layers: ["stars", "hat"] },
  { name: "산타 풀세트", layers: ["beard", "hat"] },
  { name: "루돌프 안경", layers: ["antlers", "glasses", "nose"] },
  { name: "눈 오는 산타", layers: ["hat", "snow"] },
  { name: "기본", layers: [] },
  { name: "눈사람", layers: ["ground", "scarf", "snowHat", "orangeNose", "snow"] },
  { name: "벙어리 장갑", layers: ["mittens", "snow"] },
  { name: "크리스마스 트리", layers: ["snow"], bg: "tree" },
  { name: "꼬깔", layers: ["partyHat"] },
];

let current = 4;
let view = "live"; // live | grid | viewer
let mode = "single";
let busy = false;

/* ================= 상태 메시지 ================= */
let statusTimer;
function setStatus(text, hideAfter = 0) {
  statusEl.textContent = text;
  statusEl.classList.remove("hide");
  clearTimeout(statusTimer);
  if (hideAfter) statusTimer = setTimeout(() => statusEl.classList.add("hide"), hideAfter);
}

/* ================= 카메라 ================= */
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await new Promise((r) => (video.onloadedmetadata = r));
    await video.play();
    const w = video.videoWidth, h = video.videoHeight;
    stage.style.setProperty("--aspect", `${w} / ${h}`);
    document.documentElement.style.setProperty("--ar", (w / h).toFixed(4));
    mainCanvas.width = w;
    mainCanvas.height = h;
    tiles.forEach((t) => {
      t.canvas.width = 426;
      t.canvas.height = Math.round((426 * h) / w);
    });
    setStatus("얼굴 인식 불러오는 중…");
    loadModels();
  } catch (e) {
    console.error(e);
    setStatus("카메라를 쓸 수 없어요. 브라우저에서 카메라 권한을 허용해 주세요.");
  }
}

/* ================= 얼굴·사람 인식 ================= */
let faceLandmarker = null;
let handLandmarker = null;
let segmenter = null;

async function createTask(Task, fileset, options) {
  try {
    return await Task.createFromOptions(fileset, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "GPU" },
    });
  } catch {
    return await Task.createFromOptions(fileset, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "CPU" },
    });
  }
}

async function loadModels() {
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM);
    faceLandmarker = await createTask(FaceLandmarker, fileset, {
      baseOptions: { modelAssetPath: FACE_MODEL },
      runningMode: "VIDEO",
      numFaces: 4,
      minFaceDetectionConfidence: 0.35,
      minFacePresenceConfidence: 0.35,
      minTrackingConfidence: 0.35,
    });
    setStatus("준비 완료! 🎄", 1800);
    handLandmarker = await createTask(HandLandmarker, fileset, {
      baseOptions: { modelAssetPath: HAND_MODEL },
      runningMode: "VIDEO",
      numHands: 4,
      minHandDetectionConfidence: 0.4,
      minHandPresenceConfidence: 0.4,
      minTrackingConfidence: 0.4,
    });
    segmenter = await createTask(ImageSegmenter, fileset, {
      baseOptions: { modelAssetPath: SEG_MODEL },
      runningMode: "VIDEO",
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
  } catch (e) {
    console.error(e);
    setStatus("얼굴 인식을 불러오지 못했어요 (인터넷 연결 확인)", 4000);
  }
}

/* ---------- 추적기: 얼굴·손마다 고유 트랙을 유지 ----------
   감지기가 돌려주는 순서는 프레임마다 바뀔 수 있어서,
   이전 프레임과 위치가 가장 가까운 것끼리 짝지어 같은 대상으로 이어 간다.
   - maxMiss: 이 프레임 수만큼 놓쳐도 소품을 유지 (깜빡임 방지)
   - minHits: 잘못 잡힌 것이 번쩍 나타나지 않게 이만큼 연속으로 보여야 표시 */
function makeTracker({ keys, center, size, maxMiss = 8, minHits = 2 }) {
  let tracks = [];

  function follow(t, d) {
    // 움직임이 클수록 빠르게, 가만히 있을수록 부드럽게 따라감
    const move = Math.hypot(d.c.x - t.c.x, d.c.y - t.c.y) / Math.max(d.s, 1e-3);
    const a = Math.min(0.9, 0.3 + move * 3);
    for (const k of keys) {
      const p = t.pts[k], c = d.f[k];
      p.x += (c.x - p.x) * a;
      p.y += (c.y - p.y) * a;
    }
    t.c = center(t.pts);
    t.s = size(t.pts);
    t.hits++;
    t.miss = 0;
  }

  return function update(raw) {
    const dets = raw.map((f) => ({ f, c: center(f), s: size(f) }));
    const pairs = [];
    tracks.forEach((t, ti) =>
      dets.forEach((d, di) => {
        const dist = Math.hypot(t.c.x - d.c.x, t.c.y - d.c.y);
        if (dist < Math.max(t.s, d.s) * 1.5) pairs.push([dist, ti, di]);
      })
    );
    pairs.sort((a, b) => a[0] - b[0]);
    const usedT = new Set(), usedD = new Set();
    for (const [, ti, di] of pairs) {
      if (usedT.has(ti) || usedD.has(di)) continue;
      usedT.add(ti);
      usedD.add(di);
      follow(tracks[ti], dets[di]);
    }
    tracks.forEach((t, ti) => { if (!usedT.has(ti)) t.miss++; });
    dets.forEach((d, di) => {
      if (usedD.has(di)) return;
      const pts = {};
      for (const k of keys) pts[k] = { x: d.f[k].x, y: d.f[k].y };
      tracks.push({ pts, c: d.c, s: d.s, hits: 1, miss: 0 });
    });
    tracks = tracks.filter((t) => t.miss <= maxMiss && !(t.hits < minHits && t.miss > 0));
    return tracks.filter((t) => t.hits >= minHits).map((t) => t.pts);
  };
}

let faces = [];
const trackFaces = makeTracker({
  keys: [10, 152, 4, 13, 234, 454, 33, 133, 362, 263],
  center: (f) => ({ x: (f[234].x + f[454].x) / 2, y: (f[10].y + f[152].y) / 2 }),
  size: (f) => Math.hypot(f[234].x - f[454].x, f[234].y - f[454].y),
});

// 손: 손목(0)과 손가락 뿌리 관절(5, 9, 13, 17)로 손바닥 위치·크기를 잡음
let hands = [];
const trackHands = makeTracker({
  keys: Array.from({ length: 21 }, (_, i) => i),
  center: (h) => ({ x: (h[0].x + h[5].x + h[9].x + h[17].x) / 4, y: (h[0].y + h[5].y + h[9].y + h[17].y) / 4 }),
  size: (h) => Math.hypot(h[0].x - h[9].x, h[0].y - h[9].y),
  maxMiss: 6,
});

const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");
let maskImage = null;
let maskReady = false;

function updateMask(arr, w, h) {
  if (maskCanvas.width !== w || maskCanvas.height !== h || !maskImage) {
    maskCanvas.width = w;
    maskCanvas.height = h;
    maskImage = maskCtx.createImageData(w, h);
    maskImage.data.fill(255);
  }
  const d = maskImage.data;
  for (let i = 0; i < arr.length; i++) {
    const v = Math.min(1, Math.max(0, (arr[i] - 0.35) / 0.35));
    d[i * 4 + 3] = v * 255;
  }
  maskCtx.putImageData(maskImage, 0, 0);
  maskReady = true;
}

let lastVideoTime = -1;
function detect(now) {
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  if (faceLandmarker) {
    const r = faceLandmarker.detectForVideo(video, now);
    faces = trackFaces(r.faceLandmarks || []);
  }
  const needHands = view === "grid" || EFFECTS[current].layers.includes("mittens");
  if (handLandmarker && needHands) {
    const r = handLandmarker.detectForVideo(video, now);
    hands = trackHands(r.landmarks || []);
  } else {
    hands = trackHands([]); // 안 쓰는 동안엔 오래된 손 위치를 비워 둠
  }
  const needSeg = view === "grid" || EFFECTS[current].bg || EFFECTS[current].layers.some((l) => BEHIND_PEOPLE.has(l));
  if (segmenter && needSeg) {
    const r = segmenter.segmentForVideo(video, now);
    const m = r.confidenceMasks && r.confidenceMasks[0];
    if (m) updateMask(m.getAsFloat32Array(), m.width, m.height);
    if (r.close) r.close();
  }
}

/* ================= 얼굴 좌표 계산 (거울 모드) ================= */
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

function geo(f, W, H) {
  const p = (i) => ({ x: (1 - f[i].x) * W, y: f[i].y * H });
  const L = p(454), R = p(234); // 거울 반전 후 화면 왼쪽/오른쪽 볼
  return {
    fw: Math.hypot(R.x - L.x, R.y - L.y),
    ang: Math.atan2(R.y - L.y, R.x - L.x),
    top: p(10),
    chin: p(152),
    nose: p(4),
    mouth: p(13),
    eyes: mid(mid(p(33), p(133)), mid(p(362), p(263))),
  };
}

/* ================= 그리기 도구 ================= */
function circle(c, x, y, r) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fill();
}

function starPath(c, x, y, r, rot) {
  c.beginPath();
  for (let i = 0; i < 10; i++) {
    const a = rot + (i * Math.PI) / 5 - Math.PI / 2;
    const rr = i % 2 ? r * 0.45 : r;
    c.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr);
  }
  c.closePath();
}

function fur(c, x, y, w, h) {
  const g = c.createLinearGradient(0, y, 0, y + h);
  g.addColorStop(0, "#ffffff");
  g.addColorStop(1, "#dcdcdc");
  c.fillStyle = g;
  c.beginPath();
  c.roundRect(x, y, w, h, h / 2);
  c.fill();
  const n = 12;
  for (let i = 0; i <= n; i++) {
    const px = x + h * 0.3 + ((w - h * 0.6) * i) / n;
    c.fillStyle = i % 2 ? "#f4f4f4" : "#ffffff";
    circle(c, px, y + h * 0.18, h * 0.3);
    c.fillStyle = i % 2 ? "#e2e2e2" : "#ececec";
    circle(c, px, y + h * 0.85, h * 0.28);
  }
}

function pompom(c, x, y, r) {
  const g = c.createRadialGradient(x - r * 0.3, y - r * 0.3, r * 0.1, x, y, r);
  g.addColorStop(0, "#ffffff");
  g.addColorStop(1, "#d6d6d6");
  c.fillStyle = g;
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    circle(c, x + Math.cos(a) * r * 0.35, y + Math.sin(a) * r * 0.35, r * 0.75);
  }
}

/* ---------- 소품 이미지 ---------- */
// 이미지 파일을 바꾸면 이 숫자를 올려야 브라우저가 예전 이미지를 다시 쓰지 않음
const ASSET_VERSION = 9;
function loadImg(src) {
  src += `?v=${ASSET_VERSION}`;
  const img = new Image();
  img.src = src;
  return img;
}
const IMG = {
  hat: loadImg("assets/santa_hat.png"),
  mitten: loadImg("assets/mitten.png"),
  antlers: loadImg("assets/reindeer_antlers.png"),
  nose: loadImg("assets/reindeer_nose.png"),
};
const ready = (img) => img.complete && img.naturalWidth > 0;

// 이미지를 얼굴 단위(얼굴 너비 = 1)로 그리기: 이미지의 (ax, ay) 픽셀이 원점에 오도록
function drawImg(c, img, width, ax, ay, rot = 0) {
  const s = width / img.naturalWidth;
  c.save();
  c.rotate(rot);
  c.drawImage(img, -ax * s, -ay * s, width, img.naturalHeight * s);
  c.restore();
}

/* ---------- 얼굴에 붙는 소품 (얼굴 너비 = 1 단위) ---------- */
function drawHat(c) {
  if (ready(IMG.hat)) {
    // 흰 털 띠의 아랫선(이미지에서 약 26° 기울어짐)을 이마와 나란하게 세우고,
    // 그 아랫선 가운데가 이마 위쪽(머리선 살짝 아래)에 오도록
    c.translate(0, 0.1);
    drawImg(c, IMG.hat, 1.7, 157.8, 199.4, -0.447);
    return;
  }
  drawHatShape(c);
}

function drawHatShape(c) {
  const g = c.createLinearGradient(-0.5, -1, 0.6, 0);
  g.addColorStop(0, "#f0353f");
  g.addColorStop(1, "#a30d18");
  c.fillStyle = g;
  c.beginPath();
  c.moveTo(-0.58, -0.12);
  c.bezierCurveTo(-0.52, -0.78, 0.05, -1.05, 0.45, -0.92);
  c.quadraticCurveTo(0.78, -0.8, 0.84, -0.46);
  c.quadraticCurveTo(0.68, -0.6, 0.54, -0.56);
  c.quadraticCurveTo(0.62, -0.32, 0.58, -0.12);
  c.closePath();
  c.fill();
  // 접힌 주름 그림자
  c.fillStyle = "rgba(80,0,10,.25)";
  c.beginPath();
  c.moveTo(0.3, -0.75);
  c.quadraticCurveTo(0.55, -0.55, 0.5, -0.14);
  c.lineTo(0.58, -0.12);
  c.quadraticCurveTo(0.62, -0.32, 0.54, -0.56);
  c.closePath();
  c.fill();
  fur(c, -0.66, -0.27, 1.32, 0.27);
  pompom(c, 0.84, -0.46, 0.13);
}

function drawBeard(c) {
  const g = c.createRadialGradient(0, 0.1, 0.05, 0, 0.3, 0.6);
  g.addColorStop(0, "#ffffff");
  g.addColorStop(1, "#d9d9d9");
  c.fillStyle = g;
  c.beginPath();
  c.ellipse(0, 0.3, 0.42, 0.5, 0, 0, Math.PI * 2);
  c.fill();
  for (let i = 0; i < 24; i++) {
    const a = -0.15 + ((Math.PI + 0.3) * i) / 23;
    c.fillStyle = i % 2 ? "#f2f2f2" : "#e4e4e4";
    circle(c, Math.cos(a) * 0.42, 0.3 + Math.sin(a) * 0.5, 0.085);
  }
  // 콧수염
  c.fillStyle = "#ffffff";
  c.strokeStyle = "rgba(0,0,0,.12)";
  c.lineWidth = 0.01;
  for (const s of [-1, 1]) {
    c.beginPath();
    c.ellipse(s * 0.13, -0.02, 0.17, 0.07, s * -0.25, 0, Math.PI * 2);
    c.fill();
    c.stroke();
  }
}

function drawAntlers(c) {
  if (ready(IMG.antlers)) {
    drawImg(c, IMG.antlers, 1.575, IMG.antlers.naturalWidth / 2, IMG.antlers.naturalHeight * 0.85);
    return;
  }
  for (const s of [-1, 1]) {
    c.save();
    c.scale(s, 1);
    c.strokeStyle = "#6b3e1f";
    c.lineCap = "round";
    c.lineWidth = 0.075;
    c.beginPath();
    c.moveTo(0.2, -0.02);
    c.quadraticCurveTo(0.28, -0.35, 0.44, -0.6);
    c.moveTo(0.27, -0.28);
    c.quadraticCurveTo(0.18, -0.42, 0.14, -0.56);
    c.moveTo(0.38, -0.48);
    c.quadraticCurveTo(0.52, -0.52, 0.62, -0.66);
    c.stroke();
    // 귀
    c.fillStyle = "#8a5a33";
    c.beginPath();
    c.ellipse(0.5, 0.02, 0.17, 0.075, 0.45, 0, Math.PI * 2);
    c.fill();
    c.fillStyle = "#e2b49a";
    c.beginPath();
    c.ellipse(0.51, 0.025, 0.11, 0.04, 0.45, 0, Math.PI * 2);
    c.fill();
    c.restore();
  }
}

function drawNose(c) {
  if (ready(IMG.nose)) {
    drawImg(c, IMG.nose, 0.302, IMG.nose.naturalWidth / 2, IMG.nose.naturalHeight / 2);
    return;
  }
  const g = c.createRadialGradient(-0.03, -0.04, 0.01, 0, 0, 0.11);
  g.addColorStop(0, "#ff6a5c");
  g.addColorStop(0.6, "#e0140f");
  g.addColorStop(1, "#9d0000");
  c.fillStyle = g;
  circle(c, 0, 0, 0.1);
  c.fillStyle = "rgba(255,255,255,.75)";
  c.beginPath();
  c.ellipse(-0.035, -0.045, 0.03, 0.018, -0.5, 0, Math.PI * 2);
  c.fill();
}

function drawGlasses(c) {
  const gap = 0.27; // 얼굴 가운데에서 렌즈 가운데까지 거리 (얼굴 너비 기준)
  const lw = 0.352, lh = 0.22;
  c.strokeStyle = "#e3221d";
  c.lineWidth = 0.04;
  c.fillStyle = "rgba(255,255,255,.08)";
  for (const s of [-1, 1]) {
    c.beginPath();
    c.roundRect(s * gap - lw / 2, -lh / 2, lw, lh, 0.05);
    c.fill();
    c.stroke();
  }
  const inner = gap - lw / 2, outer = gap + lw / 2;
  c.beginPath();
  // 코 다리
  c.moveTo(-inner, -0.03);
  c.quadraticCurveTo(0, -0.09, inner, -0.03);
  // 안경 다리
  c.moveTo(-outer, -0.06);
  c.lineTo(-outer - 0.1, -0.03);
  c.moveTo(outer, -0.06);
  c.lineTo(outer + 0.1, -0.03);
  c.stroke();
}

function drawPartyHat(c) {
  c.save();
  c.beginPath();
  c.moveTo(-0.3, 0);
  c.lineTo(0, -0.8);
  c.lineTo(0.3, 0);
  c.quadraticCurveTo(0, 0.07, -0.3, 0);
  c.closePath();
  c.clip();
  c.fillStyle = "#fff";
  c.fillRect(-0.4, -0.9, 0.8, 1);
  c.strokeStyle = "#d8262f";
  c.lineWidth = 0.07;
  for (let i = -8; i < 10; i++) {
    c.beginPath();
    c.moveTo(-0.4, i * 0.13);
    c.lineTo(0.4, i * 0.13 - 0.3);
    c.stroke();
  }
  const g = c.createLinearGradient(-0.3, 0, 0.3, 0);
  g.addColorStop(0, "rgba(0,0,0,0)");
  g.addColorStop(1, "rgba(0,0,0,.2)");
  c.fillStyle = g;
  c.fillRect(-0.4, -0.9, 0.8, 1);
  c.restore();
  c.fillStyle = "#e9c46a";
  circle(c, 0, -0.8, 0.055);
}

/* 눈사람 모자: 하얀 털모자 + 꼭대기 방울 + 빨간 귀마개 */
function drawSnowHat(c) {
  // 모자 몸통
  const g = c.createLinearGradient(-0.5, -0.6, 0.5, 0.1);
  g.addColorStop(0, "#ffffff");
  g.addColorStop(1, "#e4e9ee");
  c.fillStyle = g;
  c.beginPath();
  c.moveTo(-0.6, 0.06);
  c.bezierCurveTo(-0.62, -0.42, -0.3, -0.62, 0, -0.62);
  c.bezierCurveTo(0.3, -0.62, 0.62, -0.42, 0.6, 0.06);
  c.closePath();
  c.fill();
  // 복슬복슬한 가장자리
  for (let i = 0; i <= 20; i++) {
    const t = i / 20, a = Math.PI + t * Math.PI;
    c.fillStyle = i % 2 ? "#f6f8fa" : "#ffffff";
    circle(c, Math.cos(a) * 0.58, -0.25 + Math.sin(a) * 0.37, 0.06);
  }
  // 털 질감 (매 프레임 같은 위치에 찍히도록 고정 난수)
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 70; i++) {
    const x = (rnd() * 2 - 1) * 0.5, y = -0.55 + rnd() * 0.55;
    c.fillStyle = `rgba(190,200,212,${0.05 + rnd() * 0.07})`;
    circle(c, x, y, 0.008 + rnd() * 0.01);
  }
  // 이마 쪽 털 띠
  fur(c, -0.64, -0.08, 1.28, 0.2);
  // 귀마개 머리띠
  c.strokeStyle = "#c8221f";
  c.lineWidth = 0.08;
  c.lineCap = "round";
  c.beginPath();
  c.ellipse(0, 0.12, 0.6, 0.72, 0, Math.PI * 0.93, Math.PI * 2.07);
  c.stroke();
  c.strokeStyle = "rgba(255,255,255,.25)";
  c.lineWidth = 0.02;
  c.beginPath();
  c.ellipse(0, 0.12, 0.6, 0.72, 0, Math.PI * 1.08, Math.PI * 1.92);
  c.stroke();
  // 귀마개
  for (const sx of [-1, 1]) {
    const x = sx * 0.6, y = 0.32;
    const pg = c.createRadialGradient(x - sx * 0.03, y - 0.05, 0.01, x, y, 0.2);
    pg.addColorStop(0, "#f2504a");
    pg.addColorStop(0.7, "#d32a25");
    pg.addColorStop(1, "#9e1714");
    c.fillStyle = pg;
    c.beginPath();
    c.ellipse(x, y, 0.12, 0.18, sx * 0.12, 0, Math.PI * 2);
    c.fill();
    c.fillStyle = "rgba(255,255,255,.35)";
    c.beginPath();
    c.ellipse(x - sx * 0.03, y - 0.08, 0.035, 0.05, sx * 0.3, 0, Math.PI * 2);
    c.fill();
  }
  // 꼭대기 방울
  pompom(c, 0, -0.64, 0.14);
}

/* 눈사람 코: 주황색 동그라미 */
function drawOrangeNose(c) {
  // 루돌프 빨간 코와 같은 크기: 빨간 코 공 지름 ≈ 0.302 × (61/65) ≈ 0.283 → 반지름 0.142
  const k = 0.142 / 0.09;
  c.scale(k, k);
  const g = c.createRadialGradient(-0.03, -0.035, 0.005, 0, 0, 0.1);
  g.addColorStop(0, "#ffc06b");
  g.addColorStop(0.55, "#ff8a1f");
  g.addColorStop(1, "#d35f00");
  c.fillStyle = g;
  circle(c, 0, 0, 0.09);
  c.fillStyle = "rgba(255,255,255,.6)";
  c.beginPath();
  c.ellipse(-0.03, -0.04, 0.025, 0.015, -0.5, 0, Math.PI * 2);
  c.fill();
}

function drawScarf(c) {
  const colors = ["#c8202a", "#1f7a3a", "#c8202a", "#f3f3f3"];
  // 늘어진 끝
  c.save();
  c.translate(0.22, 0.26);
  c.rotate(-0.12);
  c.beginPath();
  c.roundRect(0, 0, 0.24, 0.75, 0.04);
  c.clip();
  for (let i = 0; i < 10; i++) {
    c.fillStyle = colors[i % 4];
    c.fillRect(0, i * 0.08, 0.24, 0.08);
  }
  c.restore();
  // 목에 감은 부분
  c.save();
  c.beginPath();
  c.roundRect(-0.64, 0.06, 1.28, 0.28, 0.13);
  c.clip();
  c.transform(1, 0, -0.35, 1, 0, 0);
  for (let i = 0; i < 20; i++) {
    c.fillStyle = colors[i % 4];
    c.fillRect(-0.7 + i * 0.09, 0, 0.09, 0.4);
  }
  c.restore();
}

const FACE_LAYERS = {
  hat: { at: "top", dy: -0.02, fn: drawHat },
  beard: { at: "mouth", dy: 0, fn: drawBeard },
  antlers: { at: "top", dy: 0.04, fn: drawAntlers },
  nose: { at: "nose", dy: 0, fn: drawNose },
  glasses: { at: "eyes", dy: 0, fn: drawGlasses },
  partyHat: { at: "top", dy: 0.03, fn: drawPartyHat },
  scarf: { at: "chin", dy: 0, fn: drawScarf },
  snowHat: { at: "top", dy: 0.06, fn: drawSnowHat },
  orangeNose: { at: "nose", dy: 0, fn: drawOrangeNose },
};

/* ---------- 손에 끼는 벙어리 장갑 ----------
   손목(0)에서 중지 뿌리(9) 방향으로 장갑을 세우고,
   엄지가 있는 쪽에 장갑 엄지가 오도록 좌우를 맞춘다. */
function handPts(h, W, H) {
  const pts = h.map ? h : Object.keys(h).sort((x, y) => x - y).map((k) => h[k]);
  return pts.map((q) => ({ x: (1 - q.x) * W, y: q.y * H }));
}

// mitten.png 기준 값 (잘라낸 이미지 332×497, 손가락 끝이 아래쪽, 엄지가 왼쪽)
const MITTEN = {
  cuffBottom: 112, // 털 소매가 끝나는 줄 → 손목 근처
  knuckleRow: 350, // 이 줄까지가 손바닥+엄지(안 구부러짐), 아래는 손가락 부분(구부러짐)
  centerX: 205,    // 손바닥 부분 가운데 x
  widthScale: 1.95 / 385, // 손목~중지 뿌리 길이 1당 이미지 1px의 가로 배율
  wristOffset: 0.1, // 소매 끝을 손목에서 손가락 쪽으로 얼마나 올릴지 (손바닥 길이 비율)
  tipExtra: 0.15,   // 손가락 끝보다 장갑 끝을 얼마나 더 길게 (손목~중지 뿌리 길이 비율)
  maxBend: 0.6,     // 손가락 부분이 꺾일 수 있는 최대 각도 (라디안, 약 35°)
  minLength: 0.6,   // 손가락을 접어도 손가락 부분이 이 길이(이미지 비율대로일 때 기준) 밑으로는 안 짧아짐
  maxLength: 2.4,   // 손가락을 펴면 이 배율까지 늘어나 손끝을 덮음
  slices: 16,       // 손가락 부분을 나누는 띠 수 (많을수록 부드럽게 휨)
};

const avgPt = (P, ids) => ({
  x: ids.reduce((a, i) => a + P[i].x, 0) / ids.length,
  y: ids.reduce((a, i) => a + P[i].y, 0) / ids.length,
});

function drawMittens(c, handsPx) {
  const img = IMG.mitten;
  if (!ready(img)) return;
  const M = MITTEN, iw = img.naturalWidth, ih = img.naturalHeight;
  for (const P of handsPx) {
    const s = Math.hypot(P[9].x - P[0].x, P[9].y - P[0].y);
    if (s < 4) continue;
    const kx = M.widthScale * s;

    // 손바닥 축: 손목 → 손가락 뿌리 관절들의 가운데
    const A0 = P[0], A1 = avgPt(P, [5, 9, 13, 17]);
    const palmLen = Math.hypot(A1.x - A0.x, A1.y - A0.y) || 1;
    const fwd = { x: (A1.x - A0.x) / palmLen, y: (A1.y - A0.y) / palmLen }; // 손가락 방향
    const theta = Math.atan2(fwd.y, fwd.x) + Math.PI / 2;
    // 엄지가 장갑 기준 오른쪽에 있으면 좌우 반전
    const thumbSide = (P[2].x - P[0].x) * Math.cos(theta) + (P[2].y - P[0].y) * Math.sin(theta);
    const flip = thumbSide > 0 ? -1 : 1;

    // 1) 손바닥+엄지+소매: 한 덩어리
    const base = { x: A0.x + (A1.x - A0.x) * M.wristOffset, y: A0.y + (A1.y - A0.y) * M.wristOffset };
    const palmRows = M.knuckleRow - M.cuffBottom;
    const ky = Math.max(0.5 * kx, Math.min(1.6 * kx, (palmLen * (1 - M.wristOffset)) / palmRows));
    c.save();
    c.translate(base.x, base.y);
    c.rotate(theta);
    c.scale(flip * kx, -ky);
    c.drawImage(img, 0, 0, iw, M.knuckleRow + 2, -M.centerX, -M.cuffBottom, iw, M.knuckleRow + 2);
    c.restore();

    // 2) 손가락 부분: 손가락 끝 쪽으로 부드럽게 휘고, 접으면 짧아짐
    const fingerRows = ih - M.knuckleRow;
    const start = { x: base.x + fwd.x * palmRows * ky, y: base.y + fwd.y * palmRows * ky };
    const A3 = avgPt(P, [7, 11, 15, 19]), A4 = avgPt(P, [8, 12, 16, 20]);
    const ld = Math.hypot(A4.x - A3.x, A4.y - A3.y) || 1;
    const tip = { x: A4.x + ((A4.x - A3.x) / ld) * M.tipExtra * s, y: A4.y + ((A4.y - A3.y) / ld) * M.tipExtra * s };
    let dx = tip.x - start.x, dy = tip.y - start.y;
    const natLen = fingerRows * ky;
    const len = Math.max(M.minLength * natLen, Math.min(M.maxLength * natLen, Math.hypot(dx, dy)));
    // 손바닥 방향 대비 꺾인 각도를 제한
    let bend = Math.atan2(dy, dx) - Math.atan2(fwd.y, fwd.x);
    bend = Math.atan2(Math.sin(bend), Math.cos(bend));
    // 손가락 부분이 짧을수록(접을수록) 덜 꺾어야 안쪽 가장자리가 뒤집히지 않음
    const bendLimit = M.maxBend * Math.min(1, len / (220 * kx));
    bend = Math.max(-bendLimit, Math.min(bendLimit, bend));
    const fa = Math.atan2(fwd.y, fwd.x) + bend;
    const end = { x: start.x + Math.cos(fa) * len, y: start.y + Math.sin(fa) * len };
    const ctrl = { x: start.x + fwd.x * len * 0.5, y: start.y + fwd.y * len * 0.5 };

    // 곡선 위 t 지점의 위치와 그 지점에서 장갑의 가로 방향(1px당 이동량)
    const at = (t) => {
      const u = 1 - t;
      const x = u * u * start.x + 2 * u * t * ctrl.x + t * t * end.x;
      const y = u * u * start.y + 2 * u * t * ctrl.y + t * t * end.y;
      let tx = 2 * u * (ctrl.x - start.x) + 2 * t * (end.x - ctrl.x);
      let ty = 2 * u * (ctrl.y - start.y) + 2 * t * (end.y - ctrl.y);
      const tl = Math.hypot(tx, ty) || 1;
      tx /= tl;
      ty /= tl;
      const rx = -ty * flip * kx, ry = tx * flip * kx;
      return { x: x - rx * M.centerX, y: y - ry * M.centerX, rx, ry }; // x,y = 이미지 왼쪽 끝
    };
    const rh = fingerRows / M.slices;
    for (let i = 0; i < M.slices; i++) {
      const q0 = at(i / M.slices), q1 = at((i + 1) / M.slices);
      const r0 = M.knuckleRow + i * rh;
      const ov = Math.max(0, Math.min(3, ih - r0 - rh)); // 띠 사이 틈 방지 (아래 띠와 겹치게)
      c.save();
      // 이미지 가로 1px → (rx, ry), 세로 1줄 → q0에서 q1까지를 rh줄로 나눈 만큼
      c.transform(q0.rx, q0.ry, (q1.x - q0.x) / rh, (q1.y - q0.y) / rh, q0.x, q0.y);
      c.drawImage(img, 0, r0, iw, rh + ov, 0, 0, iw, rh + ov);
      c.restore();
    }
  }
}

const HAND_LAYERS = { mittens: drawMittens };

/* ---------- 화면 전체 효과 (눈, 별가루, 눈더미) ---------- */
const rand = (a, b) => a + Math.random() * (b - a);
// 솜뭉치처럼 울퉁불퉁한 눈송이 모양 여러 개를 미리 만들어 둠
function makeFlake(blobs) {
  const S = 64, cv = document.createElement("canvas");
  cv.width = cv.height = S;
  const fc = cv.getContext("2d");
  for (let i = 0; i < blobs; i++) {
    const r = rand(7, 13);
    const x = S / 2 + rand(-1, 1) * (S / 2 - r - 4) * 0.75;
    const y = S / 2 + rand(-1, 1) * (S / 2 - r - 4) * 0.75;
    const g = fc.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, "rgba(255,255,255,1)");
    g.addColorStop(0.6, "rgba(255,255,255,.95)");
    g.addColorStop(1, "rgba(255,255,255,0)");
    fc.fillStyle = g;
    fc.beginPath();
    fc.arc(x, y, r, 0, Math.PI * 2);
    fc.fill();
  }
  return cv;
}
const FLAKES = [1, 2, 2, 3, 3, 4, 4, 5, 6, 7].map(makeFlake);

// 아주 작은 눈가루가 대부분이고, 가끔 큰 솜뭉치 눈
const snow = Array.from({ length: 380 }, () => {
  const depth = Math.random() ** 2.4; // 0 = 멀리(작고 느림), 1 = 가까이(크고 빠름)
  return {
    x: Math.random(), y: Math.random(),
    r: 0.0016 + depth * 0.0098,
    vy: 0.05 + depth * 0.12,
    ph: rand(0, 6.28), sway: rand(0.008, 0.03),
    rot: rand(0, 6.28), vr: rand(-1.2, 1.2),
    a: 0.75 + depth * 0.25,
    sprite: FLAKES[(Math.random() * FLAKES.length) | 0],
  };
});
const STAR_COLORS = ["#d62a2a", "#1e8a3c", "#36a852", "#b51e2e", "#f2c14e"];
const confetti = Array.from({ length: 170 }, () => ({
  x: Math.random(), y: Math.random(), s: rand(0.003, 0.008),
  vy: rand(0.02, 0.06), rot: rand(0, 6.28), vr: rand(-2, 2), ph: rand(0, 6.28),
  color: STAR_COLORS[(Math.random() * STAR_COLORS.length) | 0],
}));

let clock = 0;
function updateParticles(dt) {
  clock += dt;
  for (const p of snow) {
    p.y += p.vy * dt;
    p.x += Math.sin(clock * 0.8 + p.ph) * p.sway * dt;
    p.rot += p.vr * dt;
    if (p.y > 1.02) { p.y = -0.02; p.x = Math.random(); }
  }
  for (const p of confetti) {
    p.y += p.vy * dt;
    p.x += Math.sin(clock * 0.6 + p.ph) * 0.008 * dt;
    p.rot += p.vr * dt;
    if (p.y > 1.02) { p.y = -0.02; p.x = Math.random(); }
  }
}

/* 눈·별은 사람 뒤로 내리게: 사람 인식 마스크로 사람 부분을 지운 뒤 화면에 얹는다.
   (사람 인식이 아직 준비 안 됐으면 얼굴 주변만 비워 두는 방식으로 대신함) */
const BEHIND_PEOPLE = new Set(["snow", "stars"]);
const fxCanvas = document.createElement("canvas");
const fxCtx = fxCanvas.getContext("2d");
let usingPersonMask = false;

function drawBehindPeople(c, W, H, name) {
  if (!maskReady) {
    SCENE_LAYERS[name](c, W, H);
    return;
  }
  if (fxCanvas.width !== W || fxCanvas.height !== H) {
    fxCanvas.width = W;
    fxCanvas.height = H;
  }
  fxCtx.globalCompositeOperation = "source-over";
  fxCtx.clearRect(0, 0, W, H);
  usingPersonMask = true;
  SCENE_LAYERS[name](fxCtx, W, H);
  usingPersonMask = false;
  // 사람이 있는 자리의 눈을 지움 (마스크도 화면처럼 좌우 반전)
  fxCtx.globalCompositeOperation = "destination-out";
  fxCtx.save();
  fxCtx.translate(W, 0);
  fxCtx.scale(-1, 1);
  fxCtx.drawImage(maskCanvas, 0, 0, W, H);
  fxCtx.restore();
  fxCtx.globalCompositeOperation = "source-over";
  c.drawImage(fxCanvas, 0, 0);
}

let faceZones = [];
function setFaceZones(geos) {
  faceZones = geos.map((g) => ({
    cx: (g.top.x + g.chin.x) / 2,
    cy: (g.top.y + g.chin.y) / 2,
    rx: g.fw * 0.62,
    ry: Math.hypot(g.chin.x - g.top.x, g.chin.y - g.top.y) * 0.72,
    cos: Math.cos(g.ang),
    sin: Math.sin(g.ang),
  }));
}
function faceClear(x, y) {
  if (usingPersonMask) return 1;
  let vis = 1;
  for (const z of faceZones) {
    const dx = x - z.cx, dy = y - z.cy;
    const u = (dx * z.cos + dy * z.sin) / z.rx;
    const v = (-dx * z.sin + dy * z.cos) / z.ry;
    const d = Math.sqrt(u * u + v * v); // 1 = 타원 경계
    vis = Math.min(vis, Math.max(0, Math.min(1, (d - 1) / 0.25)));
  }
  return vis;
}

const SCENE_LAYERS = {
  snow(c, W) {
    const cw = c.canvas.width, ch = c.canvas.height;
    for (const p of snow) {
      const x = p.x * cw, y = p.y * ch;
      const vis = faceClear(x, y);
      if (vis <= 0) continue;
      const d = p.r * W * 2.2;
      c.globalAlpha = p.a * vis;
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.translate(x, y);
      c.rotate(p.rot);
      c.drawImage(p.sprite, -d / 2, -d / 2, d, d);
    }
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.globalAlpha = 1;
  },
  stars(c, W) {
    for (const p of confetti) {
      const x = p.x * c.canvas.width, y = p.y * c.canvas.height;
      const vis = faceClear(x, y);
      if (vis <= 0) continue;
      c.globalAlpha = vis;
      c.fillStyle = p.color;
      starPath(c, x, y, p.s * W, p.rot);
      c.fill();
    }
    c.globalAlpha = 1;
  },
  ground(c, W, H) {
    const g = c.createLinearGradient(0, H * 0.82, 0, H);
    g.addColorStop(0, "#ffffff");
    g.addColorStop(1, "#dfe8f3");
    c.fillStyle = g;
    c.beginPath();
    c.moveTo(0, H);
    c.lineTo(0, H * 0.88);
    const n = 6;
    for (let i = 0; i < n; i++) {
      const x0 = (W * i) / n, x1 = (W * (i + 1)) / n;
      c.quadraticCurveTo((x0 + x1) / 2, H * (i % 2 ? 0.8 : 0.84), x1, H * 0.88);
    }
    c.lineTo(W, H);
    c.closePath();
    c.fill();
  },
};

/* ---------- 트리 배경 (사람만 남기고 배경 교체) ---------- */
const bgCache = new Map();
function treeBackground(W, H) {
  const key = `${W}x${H}`;
  if (bgCache.has(key)) return bgCache.get(key);
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const c = cv.getContext("2d");
  const g = c.createRadialGradient(W * 0.55, H * 0.4, 0, W * 0.55, H * 0.4, W * 0.75);
  g.addColorStop(0, "#5fbf62");
  g.addColorStop(1, "#1d5e27");
  c.fillStyle = g;
  c.fillRect(0, 0, W, H);

  // 반짝이는 보케
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 40; i++) {
    c.fillStyle = `rgba(255,240,180,${0.05 + rnd() * 0.12})`;
    circle(c, rnd() * W, rnd() * H, (0.01 + rnd() * 0.03) * W);
  }

  // 트리
  const tx = W * 0.8, base = H * 0.95, th = H * 0.62, tw = W * 0.3;
  c.fillStyle = "#5b3a1e";
  c.fillRect(tx - tw * 0.06, base - th * 0.1, tw * 0.12, th * 0.1);
  const layers = [
    [base - th * 0.08, tw, th * 0.42],
    [base - th * 0.36, tw * 0.78, th * 0.38],
    [base - th * 0.62, tw * 0.55, th * 0.36],
  ];
  layers.forEach(([by, w, h], i) => {
    c.fillStyle = i % 2 ? "#0f5a24" : "#0b4a1d";
    c.beginPath();
    c.moveTo(tx - w / 2, by);
    c.lineTo(tx, by - h);
    c.lineTo(tx + w / 2, by);
    c.closePath();
    c.fill();
  });
  // 전구
  const bulbs = ["#ff4d4d", "#ffd166", "#4dd2ff", "#ff8fd8", "#9dff6b"];
  for (let i = 0; i < 46; i++) {
    const t = rnd();
    const y = base - th * 0.1 - t * th * 0.78;
    const half = (tw / 2) * (1 - t) * 0.9;
    const x = tx + (rnd() * 2 - 1) * half;
    c.shadowColor = bulbs[i % 5];
    c.shadowBlur = W * 0.012;
    c.fillStyle = bulbs[i % 5];
    circle(c, x, y, W * 0.0045);
  }
  c.shadowBlur = 0;
  // 별
  c.fillStyle = "#ffd54a";
  c.shadowColor = "#ffe9a0";
  c.shadowBlur = W * 0.02;
  starPath(c, tx, base - th * 0.97, W * 0.028, 0);
  c.fill();
  c.shadowBlur = 0;
  // 선물
  const gifts = [["#d62a2a", -0.62], ["#f2c14e", 0.5], ["#4a7bd6", -0.3]];
  for (const [col, off] of gifts) {
    const gx = tx + off * tw * 0.5, s = W * 0.05;
    c.fillStyle = col;
    c.fillRect(gx - s / 2, base - s, s, s);
    c.fillStyle = "rgba(255,255,255,.85)";
    c.fillRect(gx - s * 0.08, base - s, s * 0.16, s);
  }
  // 글씨
  c.font = `italic 700 ${Math.round(H * 0.1)}px Georgia, "Times New Roman", serif`;
  c.textAlign = "right";
  c.lineWidth = H * 0.012;
  c.strokeStyle = "#a3161d";
  c.strokeText("Merry Christmas", W * 0.97, H * 0.14);
  c.fillStyle = "#ffe36e";
  c.fillText("Merry Christmas", W * 0.97, H * 0.14);

  bgCache.set(key, cv);
  return cv;
}

const personCanvas = document.createElement("canvas");
const pctx = personCanvas.getContext("2d");
function personLayer(W, H) {
  if (personCanvas.width !== W || personCanvas.height !== H) {
    personCanvas.width = W;
    personCanvas.height = H;
  }
  pctx.globalCompositeOperation = "source-over";
  pctx.clearRect(0, 0, W, H);
  pctx.save();
  pctx.translate(W, 0);
  pctx.scale(-1, 1);
  pctx.drawImage(maskCanvas, 0, 0, W, H);
  pctx.globalCompositeOperation = "source-in";
  pctx.drawImage(video, 0, 0, W, H);
  pctx.restore();
  pctx.globalCompositeOperation = "source-over";
  return personCanvas;
}

/* ================= 한 화면 그리기 ================= */
function drawVideo(c, W, H) {
  c.save();
  c.translate(W, 0);
  c.scale(-1, 1);
  c.drawImage(video, 0, 0, W, H);
  c.restore();
}

function render(c, W, H, effect) {
  if (effect.bg === "tree" && maskReady) {
    c.drawImage(treeBackground(W, H), 0, 0);
    c.drawImage(personLayer(W, H), 0, 0);
  } else {
    drawVideo(c, W, H);
  }
  const geos = faces.map((f) => geo(f, W, H));
  setFaceZones(geos);
  for (const name of effect.layers) {
    if (SCENE_LAYERS[name]) {
      if (BEHIND_PEOPLE.has(name)) drawBehindPeople(c, W, H, name);
      else SCENE_LAYERS[name](c, W, H);
      continue;
    }
    if (HAND_LAYERS[name]) {
      HAND_LAYERS[name](c, hands.map((h) => handPts(h, W, H)), W, H);
      continue;
    }
    const L = FACE_LAYERS[name];
    for (const g of geos) {
      const pt = g[L.at];
      c.save();
      c.translate(pt.x, pt.y);
      c.rotate(g.ang);
      c.scale(g.fw, g.fw);
      c.translate(0, L.dy);
      L.fn(c);
      c.restore();
    }
  }
}

/* ================= 효과 그리드 ================= */
const tiles = EFFECTS.map((eff, i) => {
  const el = document.createElement("div");
  el.className = "tile";
  const canvas = document.createElement("canvas");
  const label = document.createElement("div");
  label.className = "label";
  label.textContent = eff.name;
  el.append(canvas, label);
  el.addEventListener("click", () => {
    current = i;
    setView("live");
  });
  gridEl.append(el);
  return { el, canvas, ctx: canvas.getContext("2d") };
});

function setView(v) {
  view = v;
  stage.classList.toggle("grid-view", v === "grid");
  stage.classList.toggle("viewer-view", v === "viewer");
  win.classList.toggle("viewing", v === "viewer");
  effectsBtn.classList.toggle("active", v === "grid");
  tiles.forEach((t, i) => t.el.classList.toggle("selected", i === current));
  if (v !== "viewer") {
    selectedId = null;
    document.querySelectorAll(".thumb").forEach((t) => t.classList.remove("selected"));
  }
  if (v === "live" && current !== 4 && !busy) setStatus(EFFECTS[current].name, 1200);
}

effectsBtn.addEventListener("click", () => setView(view === "grid" ? "live" : "grid"));

/* ================= 렌더 루프 ================= */
let last = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (video.readyState >= 2) {
    detect(now);
    updateParticles(dt);
    if (view === "grid") {
      tiles.forEach((t, i) => render(t.ctx, t.canvas.width, t.canvas.height, EFFECTS[i]));
    } else if (view === "live") {
      render(mctx, mainCanvas.width, mainCanvas.height, EFFECTS[current]);
    }
  }
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

/* ================= 촬영 ================= */
let audioCtx;
function beep(freq = 880, dur = 0.08) {
  audioCtx ??= new AudioContext();
  const o = audioCtx.createOscillator(), g = audioCtx.createGain();
  o.frequency.value = freq;
  g.gain.setValueAtTime(0.15, audioCtx.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + dur);
  o.connect(g).connect(audioCtx.destination);
  o.start();
  o.stop(audioCtx.currentTime + dur);
}
function shutterSound() {
  audioCtx ??= new AudioContext();
  const len = audioCtx.sampleRate * 0.12;
  const buf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3);
  const src = audioCtx.createBufferSource(), g = audioCtx.createGain();
  g.gain.value = 0.5;
  src.buffer = buf;
  src.connect(g).connect(audioCtx.destination);
  src.start();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function countdown(n) {
  for (let i = n; i > 0; i--) {
    countdownEl.textContent = i;
    countdownEl.classList.remove("show");
    void countdownEl.offsetWidth;
    countdownEl.classList.add("show");
    beep(i === 1 ? 1175 : 880);
    await sleep(900);
  }
  countdownEl.classList.remove("show");
}

function flash() {
  flashEl.classList.remove("go");
  void flashEl.offsetWidth;
  flashEl.classList.add("go");
  shutterSound();
}

function snap() {
  const cv = document.createElement("canvas");
  cv.width = video.videoWidth;
  cv.height = video.videoHeight;
  render(cv.getContext("2d"), cv.width, cv.height, EFFECTS[current]);
  return cv;
}

function toBlob(cv) {
  return new Promise((r) => cv.toBlob(r, "image/jpeg", 0.92));
}

async function shoot() {
  if (busy || video.readyState < 2) return;
  busy = true;
  shutterBtn.disabled = true;
  if (view !== "live") setView("live");
  statusEl.classList.add("hide");
  try {
    let out;
    if (mode === "single") {
      await countdown(3);
      out = snap();
      flash();
    } else {
      const shots = [];
      for (let i = 0; i < 4; i++) {
        await countdown(i === 0 ? 3 : 2);
        shots.push(snap());
        flash();
        await sleep(500);
      }
      const W = shots[0].width / 2, H = shots[0].height / 2, gap = Math.round(W * 0.02);
      out = document.createElement("canvas");
      out.width = W * 2 + gap * 3;
      out.height = H * 2 + gap * 3;
      const c = out.getContext("2d");
      c.fillStyle = "#fff";
      c.fillRect(0, 0, out.width, out.height);
      shots.forEach((s, i) => c.drawImage(s, gap + (i % 2) * (W + gap), gap + Math.floor(i / 2) * (H + gap), W, H));
    }
    const blob = await toBlob(out);
    const id = await addPhoto(blob);
    addThumb({ id, blob, created: Date.now() }, true);
  } catch (e) {
    console.error(e);
    setStatus("저장하지 못했어요", 2500);
  } finally {
    busy = false;
    shutterBtn.disabled = false;
  }
}

shutterBtn.addEventListener("click", shoot);

document.querySelectorAll(".mode").forEach((b) =>
  b.addEventListener("click", () => {
    mode = b.dataset.mode;
    document.querySelectorAll(".mode").forEach((x) => x.classList.toggle("active", x === b));
  })
);

document.addEventListener("keydown", (e) => {
  if (e.code === "Space") {
    e.preventDefault();
    shoot();
  } else if (e.key === "Escape") {
    setView("live");
  }
});

/* ================= 사진 보관 (IndexedDB) ================= */
const dbPromise = new Promise((res, rej) => {
  const r = indexedDB.open("photo_sy", 1);
  r.onupgradeneeded = () => r.result.createObjectStore("photos", { keyPath: "id", autoIncrement: true });
  r.onsuccess = () => res(r.result);
  r.onerror = () => rej(r.error);
});

async function store(mode) {
  return (await dbPromise).transaction("photos", mode).objectStore("photos");
}
const req = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

async function addPhoto(blob) {
  return req((await store("readwrite")).add({ blob, created: Date.now() }));
}
async function deletePhoto(id) {
  return req((await store("readwrite")).delete(id));
}
async function allPhotos() {
  return req((await store("readonly")).getAll());
}

/* ================= 사진 줄 / 보기 ================= */
const photos = new Map(); // id -> { blob, created, url, el }
let selectedId = null;

function addThumb(p, scroll) {
  const url = URL.createObjectURL(p.blob);
  const el = document.createElement("button");
  el.className = "thumb";
  el.innerHTML = `<img alt="" src="${url}">`;
  el.addEventListener("click", () => openPhoto(p.id));
  stripEl.append(el);
  photos.set(p.id, { ...p, url, el });
  if (scroll) stripEl.scrollLeft = stripEl.scrollWidth;
}

function openPhoto(id) {
  const p = photos.get(id);
  if (!p) return;
  setView("viewer");
  selectedId = id;
  viewerImg.src = p.url;
  photos.forEach((x, k) => x.el.classList.toggle("selected", k === id));
}

function fileName(ts) {
  const d = new Date(ts), z = (n) => String(n).padStart(2, "0");
  return `photo_sy_${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}.jpg`;
}

$("#downloadBtn").addEventListener("click", () => {
  const p = photos.get(selectedId);
  if (!p) return;
  const a = document.createElement("a");
  a.href = p.url;
  a.download = fileName(p.created);
  a.click();
});

$("#deleteBtn").addEventListener("click", async () => {
  const id = selectedId;
  const p = photos.get(id);
  if (!p) return;
  await deletePhoto(id);
  p.el.remove();
  URL.revokeObjectURL(p.url);
  photos.delete(id);
  setView("live");
});

stage.addEventListener("click", (e) => {
  if (view === "viewer" && e.target !== viewerImg) setView("live");
});

allPhotos()
  .then((list) => list.forEach((p) => addThumb(p, false)))
  .then(() => (stripEl.scrollLeft = stripEl.scrollWidth))
  .catch(console.error);

startCamera();
