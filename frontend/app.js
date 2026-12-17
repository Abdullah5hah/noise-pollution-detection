import { drawLevelChart } from "./chart.js";
import { soundIcon } from "./icons.js";
import { startSpectrum } from "./spectrum.js";

const REFRESH_MS = 5000;
const BAND_ICONS = { Quiet: "●", Moderate: "◆", Loud: "▲", "Very loud": "■" };
const BAND_COLOURS = ["--good", "--warning", "--serious", "--critical"];
const SCALE_DBA = [30, 110];
const SCALE_DBFS = [-100, 0];
const $ = (id) => document.getElementById(id);

const deviceId = loadDeviceId();
const deviceUrl = `/api/devices/${deviceId}`;
let info = null;
let session = null; // { stream, context, socket, stopSpectrum } while listening
let scaleShown = null; // the range the level scale was last built for

function loadDeviceId() {
  let id = localStorage.getItem("deviceId");
  if (!id) {
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    id = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    localStorage.setItem("deviceId", id);
  }
  return id;
}

const readable = (label) => {
  const text = label.replaceAll("_", " ");
  return text[0].toUpperCase() + text.slice(1);
};
const percent = (p) => `${Math.round(p * 100)}%`;
const duration = (s) =>
  s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min ${s % 60} s`
    : `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;

function showError(message, id = "error") {
  $(id).textContent = message;
  $(id).hidden = !message;
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string" ? body.detail : `The server answered ${response.status}.`,
    );
  }
  return response.status === 204 ? null : response.json();
}

function drawBars(list, rows, full = Math.max(...rows.map((row) => row.size))) {
  list.replaceChildren(
    ...rows.map(({ name, size, value }) => {
      const item = document.createElement("li");
      const label = document.createElement("span");
      const track = document.createElement("span");
      const bar = document.createElement("div");
      const text = document.createElement("span");
      track.className = "track";
      label.textContent = name;
      bar.className = "bar";
      bar.style.width = `${(100 * size) / full}%`;
      track.append(bar);
      text.className = "value";
      text.textContent = value;
      item.append(label, track, text);
      return item;
    }),
  );
}

const drawTop = (list, top) =>
  drawBars(list, top.map(({ label, probability }) => ({
    name: readable(label), size: probability, value: percent(probability),
  })), 1);

function showSound(target, label, text = label ? readable(label) : "Uncertain") {
  target.icon.replaceChildren(soundIcon(label));
  target.name.textContent = text;
}

// --- Live readings ---

const liveSound = { icon: $("sound-icon"), name: $("sound") };

function buildScale(calibrated) {
  const [low, high] = calibrated ? SCALE_DBA : SCALE_DBFS;
  const position = (level) =>
    `${(100 * (Math.min(high, Math.max(low, level)) - low)) / (high - low)}%`;
  const add = (className, parent = $("scale")) => {
    const node = document.createElement("span");
    node.className = className;
    parent.append(node);
    return node;
  };
  $("scale").replaceChildren();
  const bands = calibrated ? info.bands : [{ name: "", below: null }];
  let from = low;
  bands.forEach(({ name, below }, i) => {
    const to = below ?? high;
    const segment = add(below === null ? "segment last" : "segment");
    segment.style.left = position(from);
    segment.style.width = `${(100 * (to - from)) / (high - low)}%`;
    segment.style.background = `var(${calibrated ? BAND_COLOURS[i] : "--track"})`;
    add("name", segment).textContent = name;
    from = to;
  });
  for (let level = low; level <= high; level += 20) {
    const tick = add(level === low ? "tick first" : level === high ? "tick final" : "tick");
    tick.style.left = position(level);
    tick.textContent = level;
  }
  const pointer = add("pointer");
  scaleShown = { calibrated, move: (level) => { pointer.style.left = position(level); } };
}

function showReading(reading) {
  const calibrated = reading.dba !== null;
  $("level").textContent = (calibrated ? reading.dba : reading.dbfs_a).toFixed(0);
  $("unit").textContent = calibrated ? "dB(A)" : "dBFS, not calibrated";
  $("band").textContent = reading.band ?? "Calibrate to see the real loudness";
  $("band").dataset.band = reading.band ?? "";
  $("band").dataset.icon = BAND_ICONS[reading.band] ?? "";
  if (scaleShown?.calibrated !== calibrated) buildScale(calibrated);
  scaleShown.move(calibrated ? reading.dba : reading.dbfs_a);
  const result = reading.classification;
  if (!result) return;
  showSound(liveSound, result.label);
  drawTop($("top"), result.top);
}

async function start() {
  if (!navigator.mediaDevices) {
    throw new Error("The browser only allows the microphone on localhost or HTTPS.");
  }
  const current = { stream: null, context: null, socket: null, stopSpectrum: null };
  session = current;
  // Browser voice processing changes the loudness and removes the noise to measure.
  current.stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  });
  current.context = new AudioContext();
  await current.context.audioWorklet.addModule("recorder.js");

  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}/ws/monitor`);
  current.socket = socket;
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error("Could not connect to the server."));
  });
  socket.send(JSON.stringify({
    device_id: deviceId, sample_rate: current.context.sampleRate,
  }));
  socket.onmessage = (event) => showReading(JSON.parse(event.data));
  socket.onclose = () => {
    if (session !== current) return;
    stop();
    showError("The connection to the server was lost. Start listening again.");
  };

  const recorder = new AudioWorkletNode(current.context, "recorder", {
    channelCount: 1, channelCountMode: "explicit",
  });
  recorder.port.onmessage = ({ data }) => {
    if (socket.readyState === WebSocket.OPEN) socket.send(data);
  };
  const source = current.context.createMediaStreamSource(current.stream);
  source.connect(recorder);
  await current.context.resume();
  showPanel(true);
  current.stopSpectrum = startSpectrum($("spectrum"), current.context, source);
}

function showPanel(listening) {
  $("panel").classList.toggle("listening", listening);
  $("idle").hidden = listening;
  $("live").hidden = !listening;
  $("toggle").textContent = listening ? "Stop listening" : "Start listening";
  $("status").textContent = listening ? "Listening" : "Not listening";
  $("level").textContent = "–";
  $("unit").textContent = $("band").textContent = $("band").dataset.icon = "";
  $("top").replaceChildren();
  showSound(liveSound, null, "Listening…");
  buildScale(false);
}

function stop() {
  const ended = session;
  session = null;
  ended?.stopSpectrum?.();
  ended?.stream?.getTracks().forEach((track) => track.stop());
  ended?.context?.close();
  ended?.socket?.close();
  showPanel(false);
}

$("toggle").addEventListener("click", async () => {
  showError("");
  if (session) {
    stop();
    return;
  }
  $("toggle").disabled = true;
  $("status").textContent = "Starting…";
  try {
    await start();
  } catch (error) {
    stop();
    showError(error.name === "NotAllowedError"
      ? "Microphone access was refused. Allow it in the browser's site settings."
      : error.name === "NotFoundError" ? "No microphone was found." : error.message);
  }
  $("toggle").disabled = false;
});

// --- History ---

async function refreshHistory() {
  const minutes = Number($("minutes").querySelector(":checked").value);
  const data = await request(`${deviceUrl}/history?minutes=${minutes}`);
  const { offset_db: offset, references } = data.calibration;
  const unit = offset === null ? "dBFS" : "dB(A)";
  const { summary } = data;

  $("leq").textContent = summary.leq === null ? "–" : `${summary.leq.toFixed(1)} ${unit}`;
  $("max").textContent = summary.max === null ? "–" : `${summary.max.toFixed(1)} ${unit}`;
  $("over").textContent = summary.seconds_over_limit === null
    ? "Needs calibration" : duration(summary.seconds_over_limit);
  drawLevelChart($("chart"), data.points, {
    minutes, pointSeconds: data.point_seconds, unit, limit: offset === null ? null : info.limit_dba, readable,
  });
  $("export").href = `${deviceUrl}/export.csv?minutes=${minutes}`;

  const sounds = Object.entries(summary.sounds).sort((a, b) => b[1] - a[1]);
  drawBars($("sounds"), sounds.map(([label, seconds]) => ({
    name: readable(label), size: seconds, value: duration(seconds),
  })));
  $("sounds-note").textContent = sounds.length
    ? "Time per sound in the period chosen above."
    : "Nothing yet. Sounds appear here while you listen.";

  $("reset").hidden = references === 0;
  $("calibration-state").textContent = offset === null
    ? "Not calibrated. Levels are relative (dBFS), not real-world loudness."
    : `Calibrated from ${references} reading${references === 1 ? "" : "s"}: `
      + `0 dBFS is ${offset.toFixed(1)} dB(A) on this device.`;
}

async function updateHistory() {
  try {
    await refreshHistory();
  } catch (error) {
    showError(`Could not load the history. ${error.message}`);
  }
}

$("minutes").addEventListener("change", updateHistory);

// --- Calibration and files ---

const showCalibrationError = (message) => showError(message, "calibration-error");

$("calibrate").addEventListener("submit", async (event) => {
  event.preventDefault();
  showCalibrationError("");
  try {
    await request(`${deviceUrl}/calibration`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference_dba: $("reference").valueAsNumber }),
    });
    $("reference").value = "";
    await updateHistory();
  } catch (error) {
    showCalibrationError(error.message);
  }
});

$("reset").addEventListener("click", async () => {
  try {
    await request(`${deviceUrl}/calibration`, { method: "DELETE" });
    await updateHistory();
  } catch (error) {
    showCalibrationError(error.message);
  }
});

async function identify(file) {
  const output = $("file-result");
  $("file-top").replaceChildren();
  output.textContent = `Analysing ${file.name}…`;
  const body = new FormData();
  body.append("file", file);
  try {
    const result = await request("/api/classify", { method: "POST", body });
    const icon = document.createElement("span");
    const name = document.createElement("span");
    icon.className = "icon";
    showSound({ icon, name }, result.label);
    output.replaceChildren(icon, name);
    drawTop($("file-top"), result.top);
  } catch (error) {
    output.textContent = error.message;
  }
}

$("file").addEventListener("change", () => {
  const [file] = $("file").files;
  if (file) identify(file);
  $("file").value = ""; // so that choosing the same file again works
});
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    const [file] = type === "drop" ? event.dataTransfer.files : [];
    if (file) identify(file);
  });
}

// --- Start-up ---

info = await request("/api/info");
$("known").replaceChildren(...info.classes.map((label) => {
  const item = document.createElement("li");
  item.append(soundIcon(label), readable(label));
  return item;
}));
$("over-label").textContent = `Time over ${info.limit_dba} dB(A)`;
if (info.cross_validation) {
  $("accuracy").textContent =
    `Model accuracy on unseen UrbanSound8K clips: ${percent(info.cross_validation.accuracy)} `
    + "(10-fold cross-validation). Expect less on live audio.";
}
await updateHistory();
setInterval(() => session && updateHistory(), REFRESH_MS);
new ResizeObserver(updateHistory).observe($("chart"));
