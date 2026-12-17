// Live spectrum of the microphone. Only for display: levels come from the server.
const BAR_PITCH = 12; // pixels per bar, including a gap of 3
const LOW_HZ = 50;
const HIGH_HZ = 16000;
const RANGE_DBFS = [-110, -30];
const REDUCED_MOTION_MS = 1000;

export function startSpectrum(canvas, context, source) {
  const analyser = new AnalyserNode(context, { fftSize: 4096, smoothingTimeConstant: 0.8 });
  source.connect(analyser);
  const bins = new Float32Array(analyser.frequencyBinCount);
  const hzPerBin = context.sampleRate / analyser.fftSize;
  const top = Math.min(HIGH_HZ, context.sampleRate / 2);
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const colour = getComputedStyle(canvas).getPropertyValue("--accent");
  const pen = canvas.getContext("2d");
  let frame = 0;
  let drawn = -Infinity;

  function draw(now) {
    frame = requestAnimationFrame(draw);
    if (calm.matches && now - drawn < REDUCED_MOTION_MS) return;
    drawn = now;
    const { clientWidth: width, clientHeight: height } = canvas;
    const scale = devicePixelRatio;
    if (canvas.width !== Math.round(width * scale)) {
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
    }
    pen.setTransform(scale, 0, 0, scale, 0, 0);
    pen.clearRect(0, 0, width, height);
    pen.fillStyle = colour;
    analyser.getFloatFrequencyData(bins);

    const bars = Math.floor(width / BAR_PITCH);
    const pitch = width / bars;
    const edge = (i) => (LOW_HZ * (top / LOW_HZ) ** (i / bars)) / hzPerBin;
    for (let i = 0; i < bars; i++) {
      const first = Math.floor(edge(i));
      const last = Math.min(bins.length, Math.max(first + 1, Math.floor(edge(i + 1))));
      const level = Math.max(...bins.subarray(first, last));
      const share = (level - RANGE_DBFS[0]) / (RANGE_DBFS[1] - RANGE_DBFS[0]);
      const size = 3 + (height - 3) * Math.min(1, Math.max(0, share));
      pen.beginPath();
      pen.roundRect(i * pitch, height - size, pitch - 3, size, [3, 3, 0, 0]);
      pen.fill();
    }
  }
  frame = requestAnimationFrame(draw);
  return () => cancelAnimationFrame(frame);
}
