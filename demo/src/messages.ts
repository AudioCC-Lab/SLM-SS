// Translate at render time. An in-flight job can outlive a language change.
const english = new Map<string, string>([
  // Audio input and recording
  ["LibriMix-两人示例.wav", "LibriMix · Two speakers.wav"],
  ["LibriMix-三人示例.wav", "LibriMix · Three speakers.wav"],
  ["连续波形", "Waveform"],
  ["连续表征 · 层加权", "Weighted layer features"],
  ["SOT 分段", "SOT segmentation"],
  ["检测 <SC>", "Detect <SC>"],
  ["麦克风权限被拒绝。请在浏览器地址栏的网站设置中允许麦克风，然后重试。", "Allow microphone access in your browser’s site settings and try again."],
  ["没有检测到可用麦克风。请连接或启用麦克风后重试。", "Connect or enable a microphone and try again."],
  ["麦克风暂时不可用，可能正被其他应用占用。关闭占用程序后重试。", "Your microphone is unavailable. Close other apps using it and try again."],
  ["无法开始录音。请检查浏览器的麦克风权限，或改用音频文件上传。", "Check microphone permissions or select an audio file."],
  ["请选择 WAV、FLAC、MP3、M4A、AAC、OGG、WebM 或 MP4 音频。", "Choose a WAV, FLAC, MP3, M4A, AAC, OGG, WebM or MP4 file."],
  ["音频不能超过 64 MB。", "Choose a file no larger than 64 MB."],
  ["文件较大，请先裁出需要分离的 20 秒语音。", "This file is too large. Trim it to 20 seconds and try again."],
  ["浏览器未能读取时长，分离时最多处理前 20 秒。", "Duration unknown. Only the first 20 seconds will be processed."],
  ["浏览器无法读取该文件时长；已保留原文件，将由后端安全截取至20秒并校验。", "Duration unknown. The local server will check the file and read up to 20 seconds."],
  ["仅处理前 20 秒。", "Only the first 20 seconds will be processed."],
  ["本机 Python 服务将读取录音的前 20 秒。", "The local Python server will read the first 20 seconds."],
  ["已截取前 20 秒，预听和分离均使用这一段。", "Preview and separation use the first 20 seconds."],
  ["浏览器暂时无法解码，请尝试 WAV 文件。", "The browser could not decode this file. Try a WAV file."],
  ["浏览器无法本地解码；已保留原文件，将由后端安全截取前20秒并校验。", "The browser could not decode this file. The local server will check it and read up to 20 seconds."],
  ["本机推理最多读取前 20 秒。", "Only the first 20 seconds will be processed."],
  ["浏览器无法准备该音频。请转换为 WAV 后重试。", "The browser could not read the audio. Convert it to WAV and try again."],
  ["录音停止失败。请刷新页面或改用音频文件上传。", "Could not stop recording. Reload the page or select an audio file."],
  ["当前浏览器不支持 MediaRecorder。请使用新版 Safari 或 Chrome，或上传音频文件。", "This browser cannot record audio. Try a recent version of Safari or Chrome, or select a file."],
  ["麦克风录音需要 HTTPS 或 localhost。请使用 HTTPS 演示地址，或上传音频文件。", "Recording requires HTTPS or localhost. Open the HTTPS demo or select a file."],
  ["录音过程中发生错误。请检查麦克风连接后重试，或改用文件上传。", "Recording failed. Check your microphone or select an audio file."],
  ["没有采集到音频数据。请确认麦克风未静音后重试。", "No audio was recorded. Check that your microphone is on and try again."],
  ["录音不足 2 秒，已丢弃。请重新录制一段更完整的重叠语音。", "Recording discarded. Record at least 2 seconds of overlapping speech."],
  ["已达到 20 秒录音上限并自动停止。", "Recording stopped at the 20-second limit."],
  ["录音已停止，可以先试听再开始分离。", "Recording stopped. You can listen before separating the voices."],
  ["示例暂时无法载入，请重试或选择其他音频。", "Could not load the example. Try again or select a file."],
  ["无法读取任务状态", "Could not retrieve the job status."],
  ["音频提交失败", "Could not send the audio to the local server."],
  ["本地推理中止", "Local inference stopped."],
  ["推理服务没有响应。", "The local inference server did not respond."],
  ["当前推理仍在运行，暂时不能释放模型内存。", "Wait for separation to finish before freeing model memory."],

  // Local Python service
  ["未检测到 NVIDIA CUDA 或 Apple MPS。请检查 PyTorch，或指定 --device cpu。", "CUDA and MPS are unavailable. Check PyTorch or use --device cpu."],
  ["当前 PyTorch 环境无法使用 CUDA。", "CUDA is unavailable in this PyTorch environment."],
  ["当前 PyTorch 环境无法使用 Apple MPS。", "Apple MPS is unavailable in this PyTorch environment."],
  ["分离超时。请换一段较短的语音。", "Separation timed out. Try a shorter clip."],
  ["模型生成了重复序列。请换一段重叠语音。", "The model repeated a token sequence. Try another clip with overlapping voices."],
  ["模型未在长度上限内完成分离。请换一段较短的语音。", "The model reached its token limit. Try a shorter clip."],
  ["请提供有效的非静音语音。", "Choose a recording with audible speech."],
  ["无法读取音频，请尝试 WAV、FLAC 或 MP3 文件。", "Could not read the recording. Try a WAV, FLAC or MP3 file."],
  ["读取音频超时，请换一段较短的录音。", "Audio decoding timed out. Try a shorter clip."],
  ["音频格式异常，或含有无效采样。", "Invalid audio format or sample values."],
  ["请使用至少 2 秒的录音。", "Use a recording at least 2 seconds long."],
  ["音频接近静音，请检查麦克风或选择其他录音。", "The audio is nearly silent. Check your microphone or choose another recording."],
  ["正在载入 SLM-SS 模型参数。", "Loading SLM-SS weights (FP32)"],
  ["模型参数已载入。", "Model weights loaded"],
  ["正在归一化音频。", "Normalizing audio"],
  ["WavLM 正在提取混合语音的特征。", "Extracting speech features with WavLM"],
  ["正在逐个生成语音 token。", "Generating speech tokens"],
  ["已确定一路语音的 token 序列，开始重建波形。", "One speaker’s tokens are ready. Reconstructing the waveform."],
  ["生成结束，正在完成波形重建。", "Token generation complete. Reconstructing the remaining audio."],
  ["正在载入 WavTokenizer。", "Loading WavTokenizer"],
  ["正在重建 24 kHz 语音。", "Reconstructing speech at 24 kHz"],
  ["已完成的语音可以试听。", "Separated audio is ready to play."],
  ["已进入推理队列。", "Waiting for the local model"],
  ["未能得到两路或三路完整语音，请更换录音。", "Could not recover two or three complete voices. Try another recording."],
  ["正在读取音频并转换为 16 kHz 单声道。", "Converting audio to 16 kHz mono"],
  ["分离中止。", "Separation stopped."],
  ["推理进行中。", "Separation in progress."],
  ["请先选择音频。", "Select a recording first."],
  ["不支持这种音频格式。", "Unsupported audio format."],
  ["请选择 fast 或 research。", "Choose fast or research mode."],
  ["推理队列已满，请稍后再试。", "The queue is full. Try again shortly."],

  // Browser model, codec and WebGPU worker
  ["SHA-256 校验失败", "SHA-256 verification failed."],
  ["此浏览器无法解码这段音频，请换用 WAV 文件。", "The browser could not decode this audio. Try a WAV file."],
  ["请使用至少 2 秒的语音。", "Use at least 2 seconds of speech."],
  ["音频无效或接近静音，请换一段录音。", "The recording is invalid or nearly silent. Try another clip."],
  ["已停止本次分离。", "Separation stopped."],
  ["正在读取音频", "Reading audio"],
  ["正在提取语音特征", "Extracting speech features"],
  ["浏览器无法启动 GPU 推理。", "The browser could not start GPU inference."],
  ["正在重建语音", "Reconstructing speech"],
  ["正在逐 token 生成", "Generating speech tokens"],
  ["分离完成", "Separation complete"],
  ["无法读取示例", "Could not load the example."],
  ["没有生成完整的两路或三路语音，请换一段多人录音。", "Could not recover two or three complete voices. Try another recording."],
  ["浏览器没有找到可用的硬件 GPU。请开启硬件加速并重新打开网页。", "No compatible GPU found. Enable hardware acceleration and reload the page."],
  ["当前设备无法分配所需的 GPU 缓冲区。请缩短音频后重试。", "Insufficient GPU memory. Try a shorter clip."],
  ["无效的语音频谱。", "Invalid speech spectrum."],
  ["重建音频包含非有限数值。", "The reconstructed audio contains non-finite values."],
  ["WavTokenizer 收到无效的语音编码。", "WavTokenizer received invalid speech codes."],
  ["WavLM 音频长度超出支持范围", "Audio duration is outside the supported range for WavLM."],
  ["解码出现非有限数值，无法计算候选概率。", "Non-finite decoder values prevented candidate scoring."],
  ["音频长度超出解码范围。", "Audio duration is outside the decoder’s supported range."],
  ["生成的语音出现重复，请尝试其他片段。", "The generated speech started repeating. Try a different clip."],
  ["已达生成长度上限，未检测到语音结束标记。请缩短音频再试。", "The sequence reached its limit before the end token. Try a shorter clip."],
  ["分离得到的说话人片段无效。", "The model generated an invalid speaker segment."],
]);

// Keep filenames, parameter names and browser diagnostics intact.
const prefixes = [
  ["无法从 Hugging Face 下载模型。请检查网络后重试，已缓存的分片可继续使用。", "Could not download the model from Hugging Face. Check your connection and retry. Cached files will be reused."],
  ["GPU 连接中断，请重新开始。", "GPU connection lost. Restart separation."],
  ["WebGPU 执行失败。", "WebGPU execution failed."],
  ["缺少模型参数 ", "Missing model parameter"],
];

export function message(text: string | null | undefined, zh: boolean): string {
  if (!text) return "";
  if (zh) return text;
  const direct = english.get(text);
  if (direct) return direct;

  const size = text.match(/^首次分离从 Hugging Face 下载约 ([\d.]+) MB，之后优先使用缓存$/);
  if (size) return `First run downloads about ${size[1]} MB from Hugging Face. Cached weights are reused when available.`;
  const loading = text.match(/^正在载入(?:量化后)?模型(?:\s*[（(]?FP16[）)]?)?\s*·\s*([\d.]+\s*\/\s*[\d.]+ MB)$/);
  if (loading) return `Loading the quantized model (FP16) · ${loading[1]}`;
  const tracks = text.match(/^已分离出 (\d+) 路语音。$/);
  if (tracks) return `${tracks[1]} tracks ready.`;
  const speaker = text.match(/^说话人 (\d+)$/);
  if (speaker) return `Speaker ${speaker[1]}`;

  for (const [prefix, translation] of prefixes) {
    if (!text.startsWith(prefix)) continue;
    const detail = text.slice(prefix.length).trim();
    return detail ? `${translation} ${english.get(detail) ?? detail}` : translation;
  }
  // Recording notifications can be followed by a separate trimming notice.
  return text.split(/(?<=。)\s+/).map(part => english.get(part) ?? part).join(" ");
}
