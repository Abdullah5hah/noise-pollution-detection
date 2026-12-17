// Runs on the audio thread: groups 128-sample blocks into larger chunks.
const CHUNK_SAMPLES = 4096;

class Recorder extends AudioWorkletProcessor {
  chunk = new Float32Array(CHUNK_SAMPLES);
  filled = 0;

  process([input]) {
    const channel = input[0];
    if (!channel) return true;
    for (const sample of channel) {
      this.chunk[this.filled++] = sample;
      if (this.filled === CHUNK_SAMPLES) {
        this.port.postMessage(this.chunk);
        this.filled = 0;
      }
    }
    return true;
  }
}

registerProcessor("recorder", Recorder);
