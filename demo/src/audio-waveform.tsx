"use client";

import { useEffect, useState } from "react";

type Waveform = { peaks: number[]; duration: number };

export function AudioWaveform({ file, url, knownDuration, zh = false }: { zh?: boolean; file?: File; url?: string; knownDuration?: number | null }) {
  const [waveform, setWaveform] = useState<Waveform | null>(null);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    const load = async () => {
      // Never expand an arbitrarily long compressed upload just to draw it.
      if (file && (file.size > 24 * 1024 * 1024 || !knownDuration || knownDuration > 20.2)) return;
      let context: AudioContext | null = null;
      try {
        const blob = file ?? await fetch(url!, { signal: controller.signal }).then((response) => {
          if (!response.ok) throw new Error("Waveform unavailable");
          return response.blob();
        });
        if (cancelled || !blob || blob.size > 8 * 1024 * 1024) return;
        const AudioContextConstructor = window.AudioContext
          ?? (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
        if (!AudioContextConstructor) return;
        context = new AudioContextConstructor();
        const audio = await context.decodeAudioData(await blob.arrayBuffer());
        if (cancelled) return;
        const channel = audio.getChannelData(0);
        const bins = 500;
        const peaks = Array.from({ length: bins }, (_, index) => {
          const start = Math.floor(index * channel.length / bins);
          const end = Math.floor((index + 1) * channel.length / bins);
          let peak = 0;
          for (let sample = start; sample < end; sample += 1) peak = Math.max(peak, Math.abs(channel[sample]));
          return Math.min(1, peak);
        });
        setWaveform({ peaks, duration: audio.duration });
      } catch {
        // Drawing is optional; the actual audio player remains available.
      } finally {
        await context?.close().catch(() => undefined);
      }
    };
    void load();
    return () => { cancelled = true; controller.abort(); };
  }, [file, url, knownDuration]);

  const duration = waveform?.duration ?? knownDuration;
  // Enlarge the drawing without clipping peaks or altering the audio samples.
  // Cap visual gain so near-silent recordings still look quiet.
  const maximumPeak = waveform ? Math.max(...waveform.peaks) : 0;
  const displayGain = maximumPeak > 0 ? Math.min(4, 0.9 / maximumPeak) : 1;
  const upper = waveform?.peaks.map((peak, index) => `${index * 2},${30 - peak * displayGain * 28}`).join(" L ");
  const lower = waveform?.peaks.map((peak, index) => `${index * 2},${30 + peak * displayGain * 28}`).reverse().join(" L ");
  return (
    <div className={`audio-waveform ${waveform ? "loaded" : "unavailable"}`}>
      <svg viewBox="0 0 1000 60" preserveAspectRatio="none" role="img" aria-label={waveform ? (zh ? "音频振幅波形" : "Audio waveform") : (zh ? "音频播放器轨道" : "Audio track")}>
        <line x1="0" y1="30" x2="1000" y2="30" className="waveform-baseline" />
        {waveform && <path d={`M ${upper} L ${lower} Z`} />}
      </svg>
      <div className="waveform-axis"><span>0 s</span><span>{waveform ? (zh ? "振幅波形" : "Waveform") : (zh ? "音频预览" : "Audio preview")}</span><span>{duration ? `${duration.toFixed(2)} s` : "—"}</span></div>
    </div>
  );
}
