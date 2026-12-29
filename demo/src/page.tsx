"use client";

/* eslint-disable jsx-a11y/media-has-caption -- Uploaded and separated speech has no transcript track. */

import { useCallback, useEffect, useRef, useState } from "react";
import { MethodPanel } from "./academic-panels";
import { AudioWaveform } from "./audio-waveform";

type Health = {
  status: string;
  model_state: string;
  model_error?: string | null;
  mps_available: boolean;
  cuda_available?: boolean;
  accelerator_available?: boolean;
  device_available?: boolean;
  gpu_name?: string;
  device: string;
  torch?: string | null;
  sample_available: boolean;
  mps_memory?: { allocated_gb: number; driver_gb: number; recommended_max_gb: number };
};

type OutputItem = {
  index: number;
  label: string;
  url: string;
  download_url: string;
  token_count?: number | null;
  sample_rate: number;
  committed?: boolean;
  partial?: boolean;
};

type Job = {
  id: string;
  status: "queued" | "running" | "completed" | "error";
  stage: string;
  message: string;
  filename: string;
  token_count: number;
  source_index?: number;
  speaker_changes?: number;
  sealed_source_count?: number;
  sealed_sources?: number[] | number;
  decoding_sources?: number[];
  speaker_count?: number;
  token_tail?: number[];
  tokens_per_second?: number;
  elapsed_seconds?: number;
  input_duration?: number;
  error?: string;
  outputs?: OutputItem[];
  timings?: Record<string, number>;
  speaker_token_counts?: number[];
  sample_rate?: number;
  device?: string;
  modelProgress?: number;
};

type BrowserEngine = {
  description: string;
  check: () => Promise<boolean>;
  run: (file: File, update: (job: Job) => void) => Promise<void>;
  release: () => void;
  reset: () => void;
  sample: (path: string) => Promise<Blob>;
};

type RecordingState = "idle" | "requesting" | "recording" | "stopping";
type InputSource = "upload" | "sample" | "recording" | "default";
const samples = {
  2: { path: "/api/sample", filename: "LibriMix-两人示例.wav" },
  3: { path: "./three-speaker.wav", filename: "LibriMix-三人示例.wav" },
};

const PROCESSING_WINDOW_SECONDS = 20;
const MAX_RECORDING_SECONDS = 20;
const MIN_RECORDING_SECONDS = 2;
const MAX_LOCAL_DECODE_SECONDS = 120;
const MAX_LOCAL_DECODE_BYTES = 24 * 1024 * 1024;
const RECORDING_MIME_CANDIDATES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/mp4;codecs=mp4a.40.2",
  "audio/mp4",
  "audio/ogg;codecs=opus",
  "audio/ogg",
];

const pipeline = [
  { key: "preprocess", step: "01", title: "连续波形", detail: "16 kHz · mono" },
  { key: "encode", step: "02", title: "WavLM-Large", detail: "连续表征 · 层加权" },
  { key: "autoregressive", step: "03", title: "AR LM", detail: "next-token · cross-attention" },
  { key: "split", step: "04", title: "SOT 分段", detail: "检测 <SC>" },
  { key: "codec_decode", step: "05", title: "WavTokenizer", detail: "token → 24 kHz" },
];

const stageRank: Record<string, number> = {
  queued: -1,
  preprocess: 0,
  load_model: 0,
  encode: 1,
  wavlm: 1,
  autoregressive: 2,
  ar_decode: 2,
  split: 3,
  codec: 4,
  codec_decode: 4,
  complete: 5,
};

function supportedRecordingMimeType() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") return "";
  return RECORDING_MIME_CANDIDATES.find((candidate) => MediaRecorder.isTypeSupported(candidate)) ?? "";
}

function extensionForMimeType(mimeType: string) {
  const normalized = mimeType.toLowerCase();
  if (normalized.includes("mp4")) return "m4a";
  if (normalized.includes("ogg")) return "ogg";
  if (normalized.includes("wav")) return "wav";
  return "webm";
}

function formatRecordingTime(value: number) {
  const safeValue = Math.max(0, Math.min(MAX_RECORDING_SECONDS, value));
  const minutes = Math.floor(safeValue / 60);
  const seconds = Math.floor(safeValue % 60);
  const tenths = Math.floor((safeValue % 1) * 10);
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}.${tenths}`;
}

function microphoneErrorMessage(error: unknown) {
  const name = error instanceof Error ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "麦克风权限被拒绝。请在浏览器地址栏的网站设置中允许麦克风，然后重试。";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "没有检测到可用麦克风。请连接或启用麦克风后重试。";
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return "麦克风暂时不可用，可能正被其他应用占用。关闭占用程序后重试。";
  }
  return "无法开始录音。请检查浏览器的麦克风权限，或改用音频文件上传。";
}

function readBrowserAudioDuration(file: File) {
  return new Promise<number | null>((resolve) => {
    const objectUrl = URL.createObjectURL(file);
    const audio = document.createElement("audio");
    let settled = false;
    let timeout: number | null = null;
    const finish = (value: number | null) => {
      if (settled) return;
      settled = true;
      if (timeout !== null) window.clearTimeout(timeout);
      audio.onloadedmetadata = null;
      audio.onerror = null;
      audio.removeAttribute("src");
      audio.load();
      URL.revokeObjectURL(objectUrl);
      resolve(value);
    };
    timeout = window.setTimeout(() => finish(null), 6000);
    audio.preload = "metadata";
    audio.onloadedmetadata = () => {
      finish(Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : null);
    };
    audio.onerror = () => finish(null);
    audio.src = objectUrl;
  });
}

async function decodeBrowserAudio(file: File) {
  const AudioContextConstructor = window.AudioContext
    ?? (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioContextConstructor) return null;
  let context: AudioContext | null = null;
  try {
    context = new AudioContextConstructor();
    return await context.decodeAudioData(await file.arrayBuffer());
  } catch {
    return null;
  } finally {
    await context?.close().catch(() => undefined);
  }
}

function firstSecondsAsMonoWav(buffer: AudioBuffer, originalFile: File) {
  const sampleRate = buffer.sampleRate;
  const frameCount = Math.min(buffer.length, Math.floor(sampleRate * PROCESSING_WINDOW_SECONDS));
  const bytesPerSample = 2;
  const dataLength = frameCount * bytesPerSample;
  const wav = new ArrayBuffer(44 + dataLength);
  const view = new DataView(wav);
  const writeText = (offset: number, text: string) => {
    for (let index = 0; index < text.length; index += 1) view.setUint8(offset + index, text.charCodeAt(index));
  };

  writeText(0, "RIFF");
  view.setUint32(4, 36 + dataLength, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, dataLength, true);

  const channels = Array.from(
    { length: buffer.numberOfChannels },
    (_, channel) => buffer.getChannelData(channel),
  );
  for (let frame = 0; frame < frameCount; frame += 1) {
    let sample = 0;
    for (const channel of channels) sample += channel[frame] ?? 0;
    sample = Math.max(-1, Math.min(1, sample / Math.max(1, channels.length)));
    view.setInt16(44 + frame * bytesPerSample, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }

  const baseName = originalFile.name.replace(/\.[^.]+$/, "") || "slm-ss-input";
  return new File([wav], `${baseName}-first-20s.wav`, {
    type: "audio/wav",
    lastModified: Date.now(),
  });
}

function formatBytes(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function formatSeconds(value?: number) {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value < 60) return `${value.toFixed(1)} s`;
  const minutes = Math.floor(value / 60);
  return `${minutes}m ${(value - minutes * 60).toFixed(0)}s`;
}

export default function Home({ browser }: { browser?: BrowserEngine } = {}) {
  const [activeTab, setActiveTab] = useState<"demo" | "method">("demo");
  const inputRef = useRef<HTMLInputElement>(null);
  const previewProbeRef = useRef<HTMLAudioElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const recordingChunksRef = useRef<Blob[]>([]);
  const recordingTimerRef = useRef<number | null>(null);
  const recordingLimitTimerRef = useRef<number | null>(null);
  const recordingStartedAtRef = useRef(0);
  const recordingFailedRef = useRef(false);
  const recordingStopReasonRef = useRef<"manual" | "limit">("manual");
  const filePreparationIdRef = useRef(0);
  const submittingRef = useRef(false);
  const mountedRef = useRef(true);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [inputSource, setInputSource] = useState<InputSource>("upload");
  const [captureNotice, setCaptureNotice] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [duration, setDuration] = useState<number | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loadingSample, setLoadingSample] = useState<keyof typeof samples | null>(2);
  const [preparingFile, setPreparingFile] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [recordingState, setRecordingState] = useState<RecordingState>("idle");
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [recordingError, setRecordingError] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [releasing, setReleasing] = useState(false);
  const [released, setReleased] = useState(false);

  const running = job?.status === "queued" || job?.status === "running";
  const acceleratorReady = Boolean(health?.device_available || health?.accelerator_available || health?.mps_available || health?.cuda_available);
  const deviceLabel = health?.device.toUpperCase();
  const recordingBusy = recordingState !== "idle";
  const inputBusy = recordingBusy || preparingFile || loadingSample !== null;
  const activeRank = job ? (stageRank[job.stage] ?? -1) : -1;

  useEffect(() => {
    let mounted = true;
    if (browser) {
      browser.check().then(available => {
        if (!mounted) return;
        setHealthError(!available);
        setHealth({ status: "ok", model_state: "unloaded", device: "webgpu",
          accelerator_available: available, mps_available: false, sample_available: true });
      }).catch(() => { if (mounted) setHealthError(true); });
      return () => { mounted = false; browser.release(); browser.reset(); };
    }
    const check = async () => {
      try {
        const response = await fetch(`/api/health`, { cache: "no-store" });
        if (!response.ok) throw new Error("health failed");
        const data = await response.json() as Health;
        if (mounted) {
          setHealth(data);
          setHealthError(false);
        }
      } catch {
        if (mounted) setHealthError(true);
      }
    };
    void check();
    const timer = window.setInterval(check, 5000);
    return () => {
      mounted = false;
      window.clearInterval(timer);
    };
  }, [browser]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "u") {
        event.preventDefault();
        if (!inputBusy) inputRef.current?.click();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [inputBusy]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      filePreparationIdRef.current += 1;
      submittingRef.current = false;
      if (recordingTimerRef.current !== null) window.clearInterval(recordingTimerRef.current);
      if (recordingLimitTimerRef.current !== null) window.clearTimeout(recordingLimitTimerRef.current);
      const recorder = mediaRecorderRef.current;
      if (recorder) {
        recorder.ondataavailable = null;
        recorder.onstop = null;
        recorder.onerror = null;
        if (recorder.state !== "inactive") {
          try { recorder.stop(); } catch { /* Recorder may already be stopping. */ }
        }
      }
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      previewProbeRef.current?.removeAttribute("src");
      previewProbeRef.current?.load();
    };
  }, []);

  const chooseFile = useCallback(async (
    next: File | null,
    source: InputSource = "upload",
    notice: string | null = null,
    knownDuration: number | null = null,
  ) => {
    if (!next) return;
    const preparationId = filePreparationIdRef.current + 1;
    filePreparationIdRef.current = preparationId;
    if (!next.type.startsWith("audio/") && !/\.(wav|flac|mp3|m4a|aac|ogg|oga|webm|weba|mp4)$/i.test(next.name)) {
      setPreparingFile(false);
      setSubmitError("请选择 WAV、FLAC、MP3、M4A、AAC、OGG、WebM 或 MP4 音频。");
      return;
    }
    if (next.size > 64 * 1024 * 1024) {
      setPreparingFile(false);
      setSubmitError("音频不能超过 64 MB。");
      return;
    }

    setPreparingFile(true);
    setSubmitError(null);
    setJob(null);
    setCaptureNotice(null);

    const combineNotice = (message: string) => notice ? `${notice} ${message}` : message;
    const commitPreview = (
      preparedFile: File,
      preparedDuration: number | null,
      preparedNotice: string | null,
    ) => {
      const nextUrl = URL.createObjectURL(preparedFile);
      try {
        if (previewProbeRef.current) {
          previewProbeRef.current.removeAttribute("src");
          previewProbeRef.current.load();
        }
        const probe = document.createElement("audio");
        previewProbeRef.current = probe;
        probe.preload = "metadata";
        probe.src = nextUrl;
        probe.onloadedmetadata = () => {
          if (previewProbeRef.current !== probe) return;
          if (Number.isFinite(probe.duration)) setDuration(probe.duration);
        };
        probe.onerror = () => {
          if (previewProbeRef.current === probe && preparedDuration == null) setDuration(null);
        };
        setFile(preparedFile);
        setInputSource(source);
        setCaptureNotice(preparedNotice);
        setPreviewUrl(nextUrl);
        setDuration(preparedDuration);
      } catch (error) {
        URL.revokeObjectURL(nextUrl);
        throw error;
      }
    };

    let preparedDuration = knownDuration;
    try {
      let preparedFile = next;
      let preparedNotice = notice;

      if (preparedDuration == null) preparedDuration = await readBrowserAudioDuration(next);
      if (!mountedRef.current || filePreparationIdRef.current !== preparationId) return;

      if (browser && (preparedDuration != null ? preparedDuration > MAX_LOCAL_DECODE_SECONDS : next.size > MAX_LOCAL_DECODE_BYTES)) {
        setSubmitError("文件较大，请先裁出需要分离的 20 秒语音。");
        return;
      }
      if (preparedDuration == null) {
        preparedNotice = browser ? "浏览器未能读取时长，分离时最多处理前 20 秒。" : "浏览器无法读取该文件时长；已保留原文件，将由后端安全截取至20秒并校验。";
      } else if (
        preparedDuration > PROCESSING_WINDOW_SECONDS
        || (source === "recording" && preparedDuration >= PROCESSING_WINDOW_SECONDS)
      ) {
        const safeToDecodeLocally = preparedDuration <= MAX_LOCAL_DECODE_SECONDS
          && next.size <= MAX_LOCAL_DECODE_BYTES;
        if (!safeToDecodeLocally) {
          preparedNotice = combineNotice(browser ? "仅处理前 20 秒。" : "本机 Python 服务将读取录音的前 20 秒。");
        } else {
          const decoded = await decodeBrowserAudio(next);
          if (!mountedRef.current || filePreparationIdRef.current !== preparationId) return;

          if (decoded && decoded.duration > PROCESSING_WINDOW_SECONDS) {
            preparedFile = firstSecondsAsMonoWav(decoded, next);
            preparedDuration = Math.min(PROCESSING_WINDOW_SECONDS, preparedFile.size > 44
              ? (preparedFile.size - 44) / 2 / decoded.sampleRate
              : PROCESSING_WINDOW_SECONDS);
            preparedNotice = combineNotice("已截取前 20 秒，预听和分离均使用这一段。");
          } else if (decoded) {
            preparedDuration = decoded.duration;
          } else {
            preparedNotice = combineNotice(browser ? "浏览器暂时无法解码，请尝试 WAV 文件。" : "浏览器无法本地解码；已保留原文件，将由后端安全截取前20秒并校验。");
          }
        }
      }

      if (!mountedRef.current || filePreparationIdRef.current !== preparationId) return;
      commitPreview(preparedFile, preparedDuration, preparedNotice);
    } catch {
      if (!mountedRef.current || filePreparationIdRef.current !== preparationId) return;
      try {
        commitPreview(
          next,
          preparedDuration,
          combineNotice(browser ? "本机推理最多读取前 20 秒。" : "本机 Python 服务将读取录音的前 20 秒。"),
        );
      } catch {
        setFile(null);
        setSubmitError("浏览器无法准备该音频。请转换为 WAV 后重试。");
      }
    } finally {
      if (mountedRef.current && filePreparationIdRef.current === preparationId) setPreparingFile(false);
    }
  }, [browser]);

  const clearRecordingTimers = () => {
    if (recordingTimerRef.current !== null) {
      window.clearInterval(recordingTimerRef.current);
      recordingTimerRef.current = null;
    }
    if (recordingLimitTimerRef.current !== null) {
      window.clearTimeout(recordingLimitTimerRef.current);
      recordingLimitTimerRef.current = null;
    }
  };

  const releaseRecordingStream = () => {
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    mediaStreamRef.current = null;
  };

  const stopRecording = (reason: "manual" | "limit" = "manual") => {
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state === "inactive") {
      clearRecordingTimers();
      releaseRecordingStream();
      if (mountedRef.current) setRecordingState("idle");
      return;
    }

    recordingStopReasonRef.current = reason;
    clearRecordingTimers();
    if (mountedRef.current) {
      const elapsed = (performance.now() - recordingStartedAtRef.current) / 1000;
      setRecordingSeconds(Math.min(MAX_RECORDING_SECONDS, elapsed));
      setRecordingState("stopping");
    }
    try {
      recorder.stop();
    } catch {
      releaseRecordingStream();
      mediaRecorderRef.current = null;
      if (mountedRef.current) {
        setRecordingState("idle");
        setRecordingError("录音停止失败。请刷新页面或改用音频文件上传。");
      }
    }
  };

  const startRecording = async () => {
    setRecordingError(null);
    setRecordingSeconds(0);
    setSubmitError(null);
    setCaptureNotice(null);

    if (typeof window === "undefined" || typeof window.MediaRecorder === "undefined") {
      setRecordingError("当前浏览器不支持 MediaRecorder。请使用新版 Safari 或 Chrome，或上传音频文件。");
      return;
    }
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setRecordingError("麦克风录音需要 HTTPS 或 localhost。请使用 HTTPS 演示地址，或上传音频文件。");
      return;
    }

    setRecordingState("requesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: false,
        audio: {
          channelCount: { ideal: 1 },
          sampleRate: { ideal: 48000 },
          echoCancellation: { ideal: false },
          noiseSuppression: { ideal: false },
          autoGainControl: { ideal: false },
        },
      });
      if (!mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      if (stream.getAudioTracks().length === 0) {
        stream.getTracks().forEach((track) => track.stop());
        throw new DOMException("No audio track", "NotFoundError");
      }

      const preferredMimeType = supportedRecordingMimeType();
      let recorder: MediaRecorder;
      try {
        recorder = preferredMimeType
          ? new MediaRecorder(stream, { mimeType: preferredMimeType })
          : new MediaRecorder(stream);
      } catch (error) {
        stream.getTracks().forEach((track) => track.stop());
        throw error;
      }

      mediaStreamRef.current = stream;
      mediaRecorderRef.current = recorder;
      recordingChunksRef.current = [];
      recordingFailedRef.current = false;
      recordingStopReasonRef.current = "manual";

      recorder.ondataavailable = (event: BlobEvent) => {
        if (event.data.size > 0) recordingChunksRef.current.push(event.data);
      };
      recorder.onerror = () => {
        recordingFailedRef.current = true;
        clearRecordingTimers();
        releaseRecordingStream();
        mediaRecorderRef.current = null;
        if (mountedRef.current) {
          setRecordingState("idle");
          setRecordingError("录音过程中发生错误。请检查麦克风连接后重试，或改用文件上传。");
        }
      };
      recorder.onstop = () => {
        const elapsed = Math.min(
          MAX_RECORDING_SECONDS,
          Math.max(0, (performance.now() - recordingStartedAtRef.current) / 1000),
        );
        const failed = recordingFailedRef.current;
        const chunks = recordingChunksRef.current.slice();
        const stopReason = recordingStopReasonRef.current;
        recordingChunksRef.current = [];
        recordingFailedRef.current = false;
        clearRecordingTimers();
        releaseRecordingStream();
        mediaRecorderRef.current = null;

        if (!mountedRef.current) return;
        setRecordingState("idle");
        setRecordingSeconds(elapsed);
        if (failed) return;
        if (chunks.length === 0) {
          setRecordingError("没有采集到音频数据。请确认麦克风未静音后重试。");
          return;
        }
        if (elapsed < MIN_RECORDING_SECONDS) {
          setRecordingError("录音不足 2 秒，已丢弃。请重新录制一段更完整的重叠语音。");
          return;
        }

        const finalMimeType = recorder.mimeType || chunks.find((chunk) => chunk.type)?.type || preferredMimeType || "audio/webm";
        const extension = extensionForMimeType(finalMimeType);
        const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
        const recordingFile = new File(
          [new Blob(chunks, { type: finalMimeType })],
          `slm-ss-live-${timestamp}.${extension}`,
          { type: finalMimeType, lastModified: Date.now() },
        );
        void chooseFile(
          recordingFile,
          "recording",
          stopReason === "limit" ? "已达到 20 秒录音上限并自动停止。" : "录音已停止，可以先试听再开始分离。",
          elapsed,
        );
      };

      recordingStartedAtRef.current = performance.now();
      recorder.start();
      setRecordingSeconds(0);
      setRecordingState("recording");
      recordingTimerRef.current = window.setInterval(() => {
        if (!mountedRef.current) return;
        const elapsed = (performance.now() - recordingStartedAtRef.current) / 1000;
        setRecordingSeconds(Math.min(MAX_RECORDING_SECONDS, elapsed));
      }, 100);
      recordingLimitTimerRef.current = window.setTimeout(() => {
        stopRecording("limit");
      }, MAX_RECORDING_SECONDS * 1000);
    } catch (error) {
      clearRecordingTimers();
      releaseRecordingStream();
      mediaRecorderRef.current = null;
      if (mountedRef.current) {
        setRecordingState("idle");
        setRecordingError(microphoneErrorMessage(error));
      }
    }
  };

  const loadSample = (sample: keyof typeof samples) => {
    setLoadingSample(sample);
    setSubmitError(null);
  };

  useEffect(() => {
    if (loadingSample === null) return;
    const source = samples[loadingSample];
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 10000);
    let cancelled = false;
    const fetchSample = async () => {
      try {
        const blob = browser ? await browser.sample(source.path)
          : await fetch(source.path, { signal: controller.signal }).then(response => {
            if (!response.ok) throw new Error("sample unavailable");
            return response.blob();
          });
        if (cancelled) return;
        const audio = new File([blob], source.filename, { type: "audio/wav" });
        await chooseFile(audio, loadingSample === 2 ? "default" : "sample");
      } catch {
        if (!cancelled) setSubmitError("示例暂时无法载入，请重试或选择其他音频。");
      } finally {
        window.clearTimeout(timer);
        if (!cancelled) setLoadingSample(null);
      }
    };
    void fetchSample();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [loadingSample, chooseFile, browser]);

  const pollJob = async (jobId: string) => {
    while (true) {
      await new Promise((resolve) => window.setTimeout(resolve, 700));
      const response = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
      if (!response.ok) throw new Error("无法读取任务状态");
      const current = await response.json() as Job;
      setJob(current);
      if (current.status === "completed" || current.status === "error") return;
    }
  };

  const runSeparation = async () => {
    if (!file || running || submittingRef.current || inputBusy) return;
    submittingRef.current = true;
    setSubmitting(true);
    setSubmitError(null);
    setJob(null);
    try {
      if (browser) {
        setReleased(false);
        await browser.run(file, current => { if (mountedRef.current) setJob(current); });
        return;
      }
      const response = await fetch(`/api/separate`, {
        method: "POST",
        headers: {
          "Content-Type": file.type || "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name),
          "X-Decoding-Mode": "research", // Backend preset: beam size 10.
        },
        body: file,
      });
      const created = await response.json() as Job & { message?: string };
      if (!response.ok) throw new Error(created.message || "音频提交失败");
      setJob(created);
      submittingRef.current = false;
      setSubmitting(false);
      await pollJob(created.id);
    } catch (error) {
      if (browser) {
        setJob(current => current ? { ...current, status: "error", error: error instanceof Error ? error.message : "本地推理中止" } : null);
        return;
      }
      setSubmitError(error instanceof Error ? error.message : "推理服务没有响应。");
    } finally {
      submittingRef.current = false;
      if (mountedRef.current) setSubmitting(false);
    }
  };

  const reset = () => {
    browser?.reset();
    filePreparationIdRef.current += 1;
    submittingRef.current = false;
    clearRecordingTimers();
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.ondataavailable = null;
      recorder.onstop = null;
      recorder.onerror = null;
      try { recorder.stop(); } catch { /* Recorder may already be stopping. */ }
    }
    releaseRecordingStream();
    mediaRecorderRef.current = null;
    recordingChunksRef.current = [];
    previewProbeRef.current?.removeAttribute("src");
    previewProbeRef.current?.load();
    previewProbeRef.current = null;
    setFile(null);
    setInputSource("upload");
    setCaptureNotice(null);
    setPreviewUrl(null);
    setDuration(null);
    setJob(null);
    setSubmitError(null);
    setRecordingError(null);
    setRecordingState("idle");
    setRecordingSeconds(0);
    setPreparingFile(false);
    setSubmitting(false);
    if (inputRef.current) inputRef.current.value = "";
  };

  const releaseMemory = async () => {
    if (browser) {
      browser.release();
      setReleased(true);
      return;
    }
    setReleasing(true);
    try {
      const response = await fetch(`/api/release`, { method: "POST" });
      if (!response.ok) throw new Error("release failed");
      setHealth((current) => current ? { ...current, model_state: "unloaded" } : current);
    } catch {
      setSubmitError("当前推理仍在运行，暂时不能释放模型内存。");
    } finally {
      setReleasing(false);
    }
  };

  const shownTokens = (job?.token_tail ?? []).slice(-12);
  const readyOutputs = (job?.outputs ?? []).filter((output) => output.index >= 0 && output.index < 3);
  const readyOutputsByIndex = new Map(readyOutputs.map((output) => [output.index, output]));
  const rawSealedSources = Array.isArray(job?.sealed_sources) ? job.sealed_sources : [];
  const sealedSourcesAreZeroBased = rawSealedSources.includes(0);
  const sealedSourceIndexes = rawSealedSources
    .map((source) => sealedSourcesAreZeroBased ? source : source - 1)
    .filter((source) => source >= 0 && source < 3);
  const legacySealedSourceCount = typeof job?.sealed_sources === "number" ? job.sealed_sources : undefined;
  const sealedSourceValue = job?.sealed_source_count
    ?? legacySealedSourceCount
    ?? (rawSealedSources.length > 0 ? rawSealedSources.length : undefined)
    ?? (job?.status === "completed" ? job.speaker_count : undefined)
    ?? job?.speaker_changes
    ?? 0;
  const sealedSourceCount = Math.max(0, Math.min(3, Math.trunc(sealedSourceValue)));
  const rawDecodingSources = job?.decoding_sources ?? [];
  const decodingSourcesAreZeroBased = rawDecodingSources.includes(0);
  const decodingSourceIndexes = rawDecodingSources
    .map((source) => decodingSourcesAreZeroBased ? source : source - 1)
    .filter((source) => source >= 0 && source < 3);
  const decodingSourceSet = new Set(decodingSourceIndexes);
  const activeSourceIndexes = [...new Set([
    ...readyOutputs.map((output) => output.index),
    ...sealedSourceIndexes,
    ...Array.from({ length: sealedSourceCount }, (_, index) => index),
    ...decodingSourceIndexes,
  ])].sort((left, right) => left - right);
  const visibleSourceIndexes = job?.status === "error"
    ? readyOutputs.map((output) => output.index).sort((left, right) => left - right)
    : activeSourceIndexes;

  return (
    <main className="presentation-mode">
      <header className="academic-header" id="top">
        <div className="header-content">
          <p className="report-context">语言模型驱动的语音前端处理 <span>交互演示</span></p>
          <h1>SLM-SS：基于离散 token 的语音分离</h1>
          <p className="paper-title">Token-Based Speech Separation with Speech Language Models</p>
          <div className="affiliation"><b>AudioCCLab</b><span>上海交通大学 · 听觉认知与计算声学实验室</span></div>
        </div>
      </header>

      <nav className="section-nav" aria-label="演示与论文内容">
        <div className="section-tabs" role="tablist" aria-label="页面内容">
          {([
            ["demo", "01", "交互演示"],
            ["method", "02", "模型方法"],
          ] as const).map(([key, number, label]) => (
            <button type="button" role="tab" id={`tab-${key}`} key={key}
              aria-selected={activeTab === key} aria-controls={`panel-${key}`}
              className={activeTab === key ? "selected" : ""} onClick={() => setActiveTab(key)}>
              <span>{number}</span>{label}
            </button>
          ))}
        </div>
        <div className="nav-meta">
          <span className={`device-pill ${acceleratorReady ? "online" : healthError ? "offline" : "checking"}`}>
            <i /> {browser
              ? acceleratorReady ? "WebGPU · 本机推理" : healthError ? "WebGPU 不可用" : "正在检测 WebGPU"
              : acceleratorReady ? `${deviceLabel} · 本机推理` : healthError ? "服务未连接" : "正在连接服务"}
          </span>
        </div>
      </nav>

      <div className="configuration-strip" aria-label="当前模型配置">
        <span><b>模型</b> l-s · 363M</span><span><b>编码器</b> WavLM-Large</span><span><b>输出表示</b> WavTokenizer · 单码本 · 75 Hz</span><span><b>任务</b> 2–3 人盲分离</span>
      </div>

      <section className="lab-shell" id="panel-demo" role="tabpanel" aria-labelledby="tab-demo" hidden={activeTab !== "demo"}>
        <div className="lab-header">
          <div>
            <p className="section-kicker">交互演示</p>
            <h2 id="workspace-title">混合语音与逐路分离结果</h2>
            <p className="workspace-description">选择一段两到三人同时说话的录音，逐路试听分离结果。</p>
          </div>
          <div className="privacy-note">
            <span><b>整段输入 · 逐路发布</b>无需指定说话人数或提供参考语音</span>
          </div>
        </div>

        {browser && healthError && (
          <div className="service-notice" role="status">
            <b>未检测到可用的 WebGPU 设备。</b>
            <span>请在电脑上使用启用硬件加速的 Chrome 或 Edge，或使用下方的 Python 本地版。</span>
          </div>
        )}
        {!browser && healthError && (
          <div className="service-notice" role="status">
            <b>推理服务正在连接。</b>
            <span>连接成功后这里会显示 GPU 状态；页面可以先行浏览。</span>
          </div>
        )}

        {file && (
          <div className="file-stage">
            <div className="file-card">
              <div className={`file-type ${inputSource === "recording" ? "recorded" : ""}`}>
                <b>x(t)</b><span>混合语音</span>
              </div>
              <div className="file-main">
                <div className="file-title-row">
                  <div>
                    <strong>{inputSource === "default" ? file.name.replace(/\.wav$/i, "") : file.name}</strong>
                    <span>
                      {inputSource === "default" ? "默认示例" : inputSource === "recording" ? "现场录音" : inputSource === "sample" ? "内置示例" : "本地文件"}
                      {` · ${formatBytes(file.size)} · ${formatSeconds(duration ?? undefined)} · 浏览器预听`}
                    </span>
                    {captureNotice && <span className="capture-notice" role="status">{captureNotice}</span>}
                  </div>
                  {!running && !submitting && <button type="button" onClick={reset} disabled={inputBusy}>换一个 <span>×</span></button>}
                </div>
                <AudioWaveform key={`${file.name}-${file.lastModified}-${file.size}`} file={file} knownDuration={duration} />
                {previewUrl && <audio controls src={previewUrl} preload="metadata">您的浏览器不支持音频播放。</audio>}
              </div>
            </div>

            {!job && (
              <div className="run-controls browser-run">
                <div className="browser-info"><b>音频仅在本机处理</b><span>{browser ? browser.description : "PyTorch · FP32 · Beam 10"}</span></div>
                <button className="run-button" type="button" onClick={runSeparation} disabled={submitting || inputBusy || !health || healthError || !acceleratorReady} aria-busy={submitting}>
                  <span>{submitting ? "正在提交音频…" : "开始分离"}</span><b>{submitting ? "···" : "→"}</b>
                </button>
              </div>
            )}
          </div>
        )}

        {(!file || (inputSource === "default" && !job && !submitting)) && (
          <div
            className={`drop-zone ${dragging ? "dragging" : ""} ${recordingBusy ? "recording-active" : ""} ${preparingFile ? "preparing-file" : ""}`}
            onDragEnter={(event) => {
              event.preventDefault();
              if (!inputBusy) setDragging(true);
            }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={(event) => { event.preventDefault(); setDragging(false); }}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              if (inputBusy) return;
              void chooseFile(event.dataTransfer.files[0] ?? null);
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept="audio/*,.wav,.flac,.mp3,.m4a,.aac,.ogg,.oga,.webm,.weba,.mp4"
              onChange={(event) => void chooseFile(event.target.files?.[0] ?? null)}
              aria-label="选择混合语音文件"
              disabled={inputBusy}
            />
            <div className="upload-area">
            <div className="input-section-label">文件输入</div>
            <button className="upload-orb" type="button" onClick={() => inputRef.current?.click()} aria-label="选择音频" disabled={inputBusy}>
              <svg viewBox="0 0 28 28" aria-hidden="true"><path d="M14 19V5m-5 5 5-5 5 5M6 18v6h16v-6" /></svg>
            </button>
            <strong>拖入音频，或从设备选择</strong>
            <small>至少 2 秒 · 最大 64 MB · 超过 20 秒时只处理前 20 秒</small>
            {preparingFile && (
              <div className="file-preparation" role="status" aria-live="polite">
                <i aria-hidden="true" />
                <span><b>正在检查 20 秒上限</b>读取时长；必要时在浏览器本地生成前 20 秒副本…</span>
              </div>
            )}
            <div className="drop-actions">
              <button className="primary-mini" type="button" onClick={() => inputRef.current?.click()} disabled={inputBusy}>选择音频文件</button>
              <button className="text-button" type="button" onClick={() => void loadSample(2)} disabled={(!browser && healthError) || inputBusy}>
                {loadingSample === 2 ? "载入中…" : "载入两人示例"} <span>→</span>
              </button>
              <button className="text-button" type="button" onClick={() => void loadSample(3)} disabled={inputBusy}>
                {loadingSample === 3 ? "载入中…" : "载入三人示例"} <span>→</span>
              </button>
            </div>
            </div>
            <div className={`recorder-console ${recordingState}`} aria-labelledby="recorder-title" aria-describedby="recorder-help">
              <div className="input-section-label">现场录音</div>
              <div className="recorder-signal" aria-hidden="true"><i /><i /><i /></div>
              <div className="recorder-copy" id="recorder-status" aria-live="polite">
                <b id="recorder-title">
                  {recordingState === "requesting" ? "等待麦克风权限"
                    : recordingState === "recording" ? "现场录音中"
                      : recordingState === "stopping" ? "正在生成预听音频"
                        : "直接录制一段重叠语音"}
                </b>
                <small id="recorder-help">
                  {recordingState === "requesting" ? "请在浏览器权限提示中选择允许。"
                    : recordingState === "recording" ? "按下停止完成录音；达到 20 秒会自动停止。"
                      : recordingState === "stopping" ? "正在封装浏览器录音，请稍候。"
                      : "两到三人用同一支麦克风录音，录好后点击“开始分离”。"}
                </small>
                {recordingError && <span className="recording-error" role="alert">{recordingError}</span>}
              </div>
              <div
                className="recorder-timer"
                role="timer"
                aria-label={`录音时长 ${formatRecordingTime(recordingSeconds)}，最长 20 秒`}
              >
                <b>{formatRecordingTime(recordingSeconds)}</b>
                <span>/ 00:20.0</span>
              </div>
              <button
                className={`record-button ${recordingState === "recording" ? "stop" : "start"}`}
                type="button"
                onClick={() => recordingState === "recording" ? stopRecording("manual") : void startRecording()}
                disabled={recordingState === "requesting" || recordingState === "stopping" || loadingSample !== null || preparingFile}
                aria-pressed={recordingState === "recording"}
                aria-controls="recorder-status"
                aria-label={recordingState === "recording" ? "停止录音并生成预听音频" : "开始现场录音"}
              >
                <i aria-hidden="true" />
                {recordingState === "requesting" ? "请求权限…"
                  : recordingState === "recording" ? "停止录音"
                    : recordingState === "stopping" ? "正在完成…"
                      : "开始录音"}
              </button>
            </div>
          </div>
        )}

        {submitError && <div className="error-box" role="alert"><b>无法继续</b><span>{submitError}</span></div>}

        {job && (
          <section className={`job-panel ${job.status}`} aria-live="polite" aria-label="推理状态">
            <div className="job-topline">
              <div>
                <span className="job-id">自回归解码与 codec 重建</span>
                <h3>
                  {job.status === "completed" ? "分离完成"
                    : job.status === "error" ? "推理中止"
                      : readyOutputs.length > 0 ? `已有 ${readyOutputs.length} 路分离音频可试听`
                        : job.message || "正在准备音频"}
                </h3>
                {browser && running && job.stage === "load_model" && <progress className="model-progress" value={job.modelProgress ?? 0} max="1" />}
                <p>{job.error || job.message}</p>
              </div>
              <div className="job-clock">
                {browser && running && <button type="button" className="stop-local" onClick={browser.release}>停止分离</button>}
                <b>{formatSeconds(job.elapsed_seconds ?? job.timings?.total)}</b>
                <span>{job.status === "completed" ? "模型推理用时" : "已用时间"}</span>
              </div>
            </div>

            {job.status !== "error" && (
              <div className="live-pipeline">
                {pipeline.map((item, index) => {
                  const state = job.status === "completed" || index < activeRank ? "done" : index === activeRank ? "active" : "waiting";
                  return (
                    <div className={`live-step ${state}`} key={item.key}>
                      <span>{state === "done" ? "✓" : item.step}</span>
                      <b>{item.title}</b>
                      <small>{item.detail}</small>
                    </div>
                  );
                })}
              </div>
            )}

            {(running || job.status === "completed") && (
              <div className="telemetry-grid">
                <div className="telemetry-main">
                  <div className="telemetry-label">
                    <span>{running ? "正在生成的序列尾部" : "最终序列的尾部 token"}</span>
                  </div>
                  <div className="live-tokens">
                    {shownTokens[0] !== 4096 && <b>{job.token_count > shownTokens.length ? "…" : "<SOS>"}</b>}
                    {shownTokens.map((token, index) => token === 4097
                      ? <b className="sc" key={`${token}-${index}`}>&lt;SC&gt;</b>
                      : token === 4096 || token === 4098
                        ? <b key={`${token}-${index}`}>{token === 4096 ? "<SOS>" : "<EOS>"}</b>
                        : <span key={`${token}-${index}`}>{String(token).padStart(4, "0")}</span>)}
                    {running && <i className="token-cursor" />}
                    {job.status === "completed" && shownTokens[shownTokens.length - 1] !== 4098 && <b>&lt;EOS&gt;</b>}
                  </div>
                </div>
                <div className="telemetry-stat"><b>{job.token_count || 0}</b><span>累计 token</span></div>
                <div className="telemetry-stat"><b>{job.source_index != null ? `S${job.source_index}` : "—"}</b><span>当前声源</span></div>
                <div className="telemetry-stat"><b>{job.speaker_changes ?? "—"}</b><span>&lt;SC&gt; 数量</span></div>
                <div className="telemetry-stat"><b>{job.tokens_per_second ? job.tokens_per_second.toFixed(1) : "—"}</b><span>token / s</span></div>
              </div>
            )}

            {visibleSourceIndexes.length > 0 && (
              <div className="results-grid" aria-live="polite" aria-label="逐路分离结果">
                <div className="results-topline">
                  <div>
                    <b>{job.status === "completed"
                      ? "全部可播放输出"
                      : job.status === "error"
                        ? "已完成的部分输出"
                        : "逐路可试听 · 推理仍在继续"}</b>
                    <span>{job.status === "error"
                      ? "推理已停止；下方保留已完成重建的音频。"
                      : "每一路 token 段封口并完成 codec 解码后即可立即试听。"}</span>
                  </div>
                  <span>{job.status === "error"
                    ? `${readyOutputs.length} 路可试听`
                    : `${readyOutputs.length} 路可试听 · ${visibleSourceIndexes.length - readyOutputs.length} 路重建中`}</span>
                </div>
                {visibleSourceIndexes.map((sourceIndex) => {
                  const output = readyOutputsByIndex.get(sourceIndex);
                  if (output) {
                    return (
                      <article className={`result-card ready source-${sourceIndex + 1}`} key={sourceIndex}>
                        <div className="result-number"><b>s<sub>{sourceIndex + 1}</sub></b><span>分离语音</span></div>
                        <div className="result-content">
                          <div className="result-heading">
                            <div><span>{output.partial ? "已提前完成重建" : "重建完成"}</span><h4>说话人 {sourceIndex + 1}</h4></div>
                            <span className="token-count">{output.token_count ?? "—"} tokens</span>
                          </div>
                          <AudioWaveform url={output.url} />
                          <audio controls src={output.url} preload="metadata">您的浏览器不支持音频播放。</audio>
                          <div className="result-footer">
                            <span>{(output.sample_rate / 1000).toFixed(0)} kHz · WavTokenizer 重建</span>
                            <a href={output.download_url} download={browser ? `speaker_${sourceIndex+1}.wav` : undefined}>下载 WAV ↓</a>
                          </div>
                        </div>
                      </article>
                    );
                  }
                  const isDecoding = decodingSourceSet.has(sourceIndex);
                  return (
                    <article className={`result-card pending source-${sourceIndex + 1}`} key={sourceIndex} aria-label={`说话人流 ${sourceIndex + 1} codec 解码中`}>
                      <div className="result-number"><b>s<sub>{sourceIndex + 1}</sub></b><span>分离语音</span></div>
                      <div className="result-content">
                        <div className="result-heading">
                          <div><span>token 段已封口</span><h4>说话人 {sourceIndex + 1}</h4></div>
                          <span className="token-count">CODEC</span>
                        </div>
                        <div className="codec-placeholder" role="status">
                          <i aria-hidden="true"><span /><span /><span /></i>
                          <div>
                            <b>{job.status === "error"
                              ? "该路未完成 codec 解码"
                              : isDecoding ? "WavTokenizer 解码中" : "token 段已封口，等待 codec 输出"}</b>
                            <span>{job.status === "error"
                              ? "失败前没有提交可播放文件。"
                              : "当前声源正在重建，语言模型可继续生成下一声源。"}</span>
                          </div>
                        </div>
                      </div>
                    </article>
                  );
                })}
                {job.status === "completed" && (
                  <div className="result-actions">
                    <button className="new-run" type="button" onClick={reset}>处理另一段音频 <span>↗</span></button>
                    <button className="memory-release" type="button" onClick={releaseMemory} disabled={releasing || released}>
                      {released ? "模型内存已释放" : releasing ? "正在释放…" : "释放模型内存"} <span>↓</span>
                    </button>
                  </div>
                )}
              </div>
            )}

            {job.status === "error" && (
              <button className="retry-button" type="button" onClick={() => { browser?.reset(); setJob(null); }}>重新选择或重试</button>
            )}
          </section>
        )}

        <div className="architecture-note">
          <b>当前配置</b>
          <p>混合语音 → <span>WavLM 连续表征</span> → <span>AR token 序列</span> → &lt;SC&gt; 分段 → <span>WavTokenizer 重建</span>。该单码本配置不含 NAR 阶段；逐路音频长度由生成序列决定。</p>
        </div>
      </section>

      <div id="panel-method" role="tabpanel" aria-labelledby="tab-method" hidden={activeTab !== "method"}><MethodPanel /></div>

      <footer className="demo-links">
        <a href="https://github.com/AudioCC-Lab/SLM-SS/tree/main/demo" target="_blank" rel="noopener noreferrer">Python 本地版 ↗</a>
        <a href="https://huggingface.co/AudioCC-Lab/SLM-SS" target="_blank" rel="noopener noreferrer">模型权重 ↗</a>
        <a href="https://doi.org/10.1109/TASLPRO.2026.3751943" target="_blank" rel="noopener noreferrer">IEEE T-ASLP ↗</a>
        <a href="./licenses/samples.md" target="_blank" rel="noopener noreferrer">示例来源</a>
      </footer>
    </main>
  );
}
