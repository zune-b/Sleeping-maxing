// Microphone capture for a whole night on an iPhone (Safari) or any modern
// browser. Wires the mic into SoundAnalyzer, keeps the screen awake, and
// recovers from interruptions (calls, Siri, the page being backgrounded).

import { SoundAnalyzer } from './core/analyzer.js';

const MIC_CONSTRAINTS = {
  audio: {
    // Raw signal: voice processing would erase exactly the quiet sounds we need.
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
    channelCount: 1,
  },
};

export class NightRecorder {
  constructor({ onEpoch, onStatus, soundModel } = {}) {
    this.soundModel = soundModel || null;
    this.onEpoch = onEpoch || (() => {});
    this.onStatus = onStatus || (() => {});
    this.analyzer = null;
    this.lastChunk = 0;
    this.interrupted = false;
    this.wakeLock = null;
    this._onVisibility = () => this._visibility();
  }

  get running() {
    return !!this.analyzer;
  }

  async start({ resumeFrom } = {}) {
    this.stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
    const Ctx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Ctx();
    await this.ctx.resume();

    this.analyzer = new SoundAnalyzer({
      sampleRate: this.ctx.sampleRate,
      startTime: resumeFrom?.start ?? Date.now(),
      onEpoch: (ep, i) => this.onEpoch(ep, i, this.analyzer),
      soundModel: this.soundModel,
    });
    // Continue a night that was cut short (page reload / crash).
    if (resumeFrom) this.analyzer.restore(resumeFrom);

    await this._connect();
    await this._keepAwake();
    document.addEventListener('visibilitychange', this._onVisibility);
    this.ctx.onstatechange = () => this._checkHealth();
    this.watchdog = setInterval(() => this._checkHealth(), 5000);
    this.onStatus('recording');
  }

  async _connect() {
    const ctx = this.ctx;
    this.source = ctx.createMediaStreamSource(this.stream);
    const onChunk = (samples) => {
      this.lastChunk = performance.now();
      if (this.interrupted) {
        this.interrupted = false;
        this.analyzer.resync(Date.now());
        this.onStatus('recording');
      }
      this.analyzer.push(samples);
    };
    try {
      await ctx.audioWorklet.addModule(new URL('./capture-worklet.js', import.meta.url));
      this.node = new AudioWorkletNode(ctx, 'capture', { numberOfInputs: 1, numberOfOutputs: 1 });
      this.node.port.onmessage = (e) => onChunk(e.data);
    } catch {
      // Older browsers: deprecated but widely available.
      this.node = ctx.createScriptProcessor(4096, 1, 1);
      this.node.onaudioprocess = (e) => onChunk(new Float32Array(e.inputBuffer.getChannelData(0)));
    }
    // The node outputs silence; connecting it keeps the graph pulling audio.
    this.source.connect(this.node);
    this.node.connect(ctx.destination);
    for (const track of this.stream.getAudioTracks()) {
      track.onended = () => this._checkHealth();
      track.onmute = () => this._checkHealth();
    }
    this.lastChunk = performance.now();
  }

  async _keepAwake() {
    try {
      if ('wakeLock' in navigator && document.visibilityState === 'visible') {
        this.wakeLock = await navigator.wakeLock.request('screen');
        this.wakeLock.addEventListener('release', () => { this.wakeLock = null; });
      }
    } catch {
      this.wakeLock = null;
    }
  }

  get hasWakeLock() {
    return !!this.wakeLock;
  }

  async _visibility() {
    if (document.visibilityState === 'visible' && this.running) {
      if (!this.wakeLock) await this._keepAwake();
      this._checkHealth();
    }
  }

  async _checkHealth() {
    if (!this.running || this._healing) return;
    const stalled = performance.now() - this.lastChunk > 8000;
    const ended = this.stream.getAudioTracks().some((t) => t.readyState === 'ended');
    if (!stalled && !ended && this.ctx.state === 'running') {
      this.analyzer.resync(Date.now()); // no-op unless the clocks drifted >2 s
      return;
    }
    this._healing = true;
    try {
      if (!this.interrupted) {
        this.interrupted = true;
        this.onStatus('interrupted');
      }
      if (this.ctx.state !== 'running') await this.ctx.resume().catch(() => {});
      if (ended && document.visibilityState === 'visible') {
        // iOS ends the mic track after some interruptions; ask for a new one.
        this._disconnect();
        this.stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
        await this._connect();
      }
    } catch {
      /* try again on the next tick */
    } finally {
      this._healing = false;
    }
  }

  _disconnect() {
    try { this.source?.disconnect(); } catch { /* already gone */ }
    try { this.node?.disconnect(); } catch { /* already gone */ }
    for (const t of this.stream?.getTracks() || []) t.stop();
  }

  /** Stop and return the finished night log. */
  async stop() {
    if (!this.running) return null;
    clearInterval(this.watchdog);
    document.removeEventListener('visibilitychange', this._onVisibility);
    const log = this.analyzer.finish();
    this.analyzer = null;
    this._disconnect();
    await this.ctx.close().catch(() => {});
    await this.wakeLock?.release().catch(() => {});
    this.wakeLock = null;
    this.onStatus('stopped');
    return log;
  }
}

/**
 * Gentle alarm: a soft chime that grows louder over ~1 min. Played only after
 * the mic is released, so iOS routes it to the loudspeaker. The Audio Session
 * API (Safari 16.4+) lets it play even with the ringer switch on silent.
 */
export class Chime {
  async start() {
    try { if (navigator.audioSession) navigator.audioSession.type = 'playback'; } catch { /* unsupported */ }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Ctx();
    await this.ctx.resume();
    this.master = this.ctx.createGain();
    this.master.gain.value = 0.05;
    this.master.gain.linearRampToValueAtTime(0.9, this.ctx.currentTime + 60);
    this.master.connect(this.ctx.destination);
    const notes = [523.25, 659.25, 783.99, 1046.5];
    let k = 0;
    const ring = () => {
      const t = this.ctx.currentTime;
      const f = notes[k++ % notes.length];
      for (const [mult, amp] of [[1, 0.6], [2, 0.25], [3, 0.1]]) {
        const o = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        o.frequency.value = f * mult;
        g.gain.setValueAtTime(0, t);
        g.gain.linearRampToValueAtTime(amp, t + 0.02);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 2.2);
        o.connect(g).connect(this.master);
        o.start(t);
        o.stop(t + 2.3);
      }
    };
    ring();
    this.timer = setInterval(ring, 900);
  }

  async stop() {
    clearInterval(this.timer);
    await this.ctx?.close().catch(() => {});
    try { if (navigator.audioSession) navigator.audioSession.type = 'auto'; } catch { /* unsupported */ }
  }
}
