export function MethodPanel({ zh = false }: { zh?: boolean } = {}) {
  const rows = zh
    ? [
        ["预测对象", "掩码、频谱、时域表征或波形", "离散的声学 token"],
        ["训练目标", "信号重建损失，如负 SI-SDR", "下一枚 token 的交叉熵损失"],
        ["生成过程", "通常并行估计整段语音", "逐个生成 token，遇到 <EOS> 时停止"],
        ["说话人区分", "常用多个输出头和排列不变训练（PIT）", "在同一序列中用 <SC> 分隔说话人"],
        ["波形重建", "应用掩码或用解码器还原波形", "用预训练的 WavTokenizer 解码器逐路重建"],
      ]
    : [
        ["Prediction", "Masks, spectra, time-domain features or waveforms", "Discrete acoustic tokens"],
        ["Training loss", "Signal reconstruction loss, such as negative SI-SDR", "Cross-entropy for the next token"],
        ["Generation", "Typically estimates the full utterance in parallel", "Generates one token at a time until <EOS>"],
        ["Speaker assignment", "Often uses separate output heads and permutation invariant training (PIT)", "Uses <SC> to separate speakers in one sequence"],
        ["Reconstruction", "Applies a mask or decodes a waveform from estimated features", "Decodes each speaker with the pretrained WavTokenizer decoder"],
      ];

  return (
    <section className="academic-section" aria-labelledby="method-title">
      <div className="section-intro">
        <div>
          <p className="section-kicker">{zh ? "方法说明" : "Method"}</p>
          <h2 id="method-title">{zh ? "单码本语音分离的条件生成过程" : "Speech separation with a single codebook"}</h2>
        </div>
        <p>{zh ? "演示使用 l_s 模型和 WavTokenizer。" : "The demo uses the l_s model and WavTokenizer."}</p>
      </div>

      <article className="paper-reference" aria-labelledby="paper-reference-title">
        <div className="paper-reference-meta">
          <p className="section-kicker">{zh ? "论文原文" : "Paper"}</p>
          <span className="paper-status">IEEE T-ASLP · 2027</span>
        </div>
        <h3 id="paper-reference-title" lang="en">SLM-SS: Token-Based Speech Separation With Speech Language Models</h3>
        <p className="paper-authors">
          Chenda Li<sup>*</sup>, Tianhua Li<sup>*</sup>, Yiming Chen, Wei Wang, Jiahe Wang, Xin Zhou, Yanmin Qian
          <br /><sup>*</sup> {zh ? "共同第一作者" : "These authors contributed equally."}
        </p>
        <p className="paper-affiliation">{zh ? "上海交通大学" : "Shanghai Jiao Tong University"} · IEEE T-ASLP · Vol. 35, pp. 298–312, 2027</p>
        <nav className="paper-links" aria-label={zh ? "论文和代码" : "Paper and code"}>
          <a href="https://doi.org/10.1109/TASLPRO.2026.3751943" target="_blank" rel="noopener noreferrer">{zh ? "IEEE 正式版" : "IEEE Xplore"}<span aria-hidden="true">↗</span></a>
          <a href="https://arxiv.org/pdf/2610.27785" target="_blank" rel="noopener noreferrer">arXiv PDF<span aria-hidden="true">↗</span></a>
          <a href="https://doi.org/10.1109/ICASSP55912.2026.11463173" target="_blank" rel="noopener noreferrer">ICASSP 2026<span aria-hidden="true">↗</span></a>
          <a href="https://github.com/AudioCC-Lab/SLM-SS" target="_blank" rel="noopener noreferrer">{zh ? "GitHub 仓库" : "GitHub repository"}<span aria-hidden="true">↗</span></a>
        </nav>
      </article>

      <div className="method-flow" aria-label={zh
        ? "混合语音经 WavLM 编码、自回归解码和序列分段后，由 WavTokenizer 重建各路波形"
        : "WavLM encodes the mixture. The decoder generates tokens, which are split by speaker and decoded into waveforms by WavTokenizer."}>
        <div><span>{zh ? "输入" : "Input"}</span><strong>{zh ? "混合语音" : "Mixture"}</strong><small>{zh ? "16 kHz · 单声道" : "16 kHz · mono"}</small></div><b aria-hidden="true">→</b>
        <div><span>{zh ? "连续表征" : "Features"}</span><strong>WavLM Large</strong><small>{zh ? "多层特征加权融合" : "Weighted layer sum"}</small></div><b aria-hidden="true">→</b>
        <div className="flow-emphasis"><span>{zh ? "条件生成" : "Generation"}</span><strong>AR decoder</strong><small>{zh ? "交叉注意力 · 10 层" : "10 layers · cross-attention"}</small></div><b aria-hidden="true">→</b>
        <div><span>{zh ? "序列分段" : "Segmentation"}</span><strong>{zh ? "按说话人切分" : "Split at <SC>"}</strong><small>{zh ? "以 <SC> 标记边界" : "One stream per speaker"}</small></div><b aria-hidden="true">→</b>
        <div><span>{zh ? "波形重建" : "Reconstruction"}</span><strong>WavTokenizer</strong><small>{zh ? "各路输出 · 24 kHz" : "24 kHz per speaker"}</small></div>
      </div>

      <div className="method-columns">
        <article>
          <h3><span>01</span> {zh ? "混合语音的连续表征" : "Encoding the mixture"}</h3>
          <p>{zh
            ? <>WavLM 直接读取混合语音波形。模型将编码器各层的特征加权融合，得到连续表征 H<sub>mix</sub>。解码器通过交叉注意力读取这一表征。</>
            : <>WavLM takes the mixture waveform as input. A weighted sum of features from its layers gives a continuous representation H<sub>mix</sub>. The decoder reads these features through cross-attention.</>}</p>
          <p className="method-detail">{zh
            ? "训练时，我们微调预训练的 WavLM 编码器，并从头训练采用 Whisper 架构的自回归解码器。"
            : "We fine-tune the pretrained WavLM encoder and train a Whisper-style autoregressive decoder from scratch."}</p>
        </article>
        <article>
          <h3><span>02</span> {zh ? "逐步预测声学 token" : "Predicting acoustic tokens"}</h3>
          <p>{zh
            ? <>每一步，解码器根据 H<sub>mix</sub> 和此前的 token 预测下一枚 token。训练时，前面的 token 来自参考序列（teacher forcing）。推理时，模型使用自己生成的 token。</>
            : <>At each step, the decoder predicts the next token from H<sub>mix</sub> and the preceding tokens. During training, these come from the reference sequence (teacher forcing). At inference, the model uses its own predictions.</>}</p>
          <div className="academic-equation" aria-label={zh
            ? "给定混合语音，输出序列的概率等于每一步的条件概率之积"
            : "Given the mixture, the sequence probability is the product of the conditional probabilities of its tokens."}>
            <i>p</i>(O | H<sub>mix</sub>) = <span className="math-product"><sup>N</sup>∏<sub>n=1</sub></span> <i>p</i>(o<sub>n</sub> | o<sub>&lt;n</sub>, H<sub>mix</sub>)
          </div>
          <p className="method-detail">{zh
            ? <>输出序列 O 共含 N 枚 token，o<sub>n</sub> 为其中第 n 枚。</>
            : <>The output sequence O contains N tokens. Its nth token is o<sub>n</sub>.</>}</p>
        </article>
      </div>

      <article className="serialization-section">
        <div>
          <p className="section-kicker">{zh ? "序列化输出（SOT）" : "Serialized output training (SOT)"}</p>
          <h3>{zh ? "将两到三位说话人的语音编码为一条序列" : "One sequence for two or three speakers"}</h3>
          <p>{zh ? "三人混音对应两个说话人边界 <SC>，如下图所示。两人混音只需一个。" : "The three-speaker example below has two <SC> markers. A two-speaker mixture needs just one."}</p>
        </div>
        <div className="sequence-example" aria-label={zh
          ? "序列起点、说话人一、边界、说话人二、边界、说话人三、序列终点"
          : "Start of sequence, speaker one, boundary, speaker two, boundary, speaker three, end of sequence"}>
          <b>&lt;SOS&gt;</b>
          <span className="source-segment source-1">{zh ? "说话人 1 的声学 token" : "Speaker 1 tokens"}</span>
          <b className="sc">&lt;SC&gt;</b>
          <span className="source-segment source-2">{zh ? "说话人 2 的声学 token" : "Speaker 2 tokens"}</span>
          <b className="sc">&lt;SC&gt;</b>
          <span className="source-segment source-3">{zh ? "说话人 3 的声学 token" : "Speaker 3 tokens"}</span>
          <b>&lt;EOS&gt;</b>
        </div>
        <div className="sequence-legend">
          <span><b>4096</b> {zh ? "个声学码字" : "codebook entries"}</span>
          <span><b>75 Hz</b> {zh ? "每秒 75 枚 token" : "token rate"}</span>
          <span><b>&lt;SC&gt;</b> {zh ? "说话人边界" : "speaker change"}</span>
          <span><b>&lt;EOS&gt;</b> {zh ? "序列结束" : "end of sequence"}</span>
        </div>
        <p className="method-detail">{zh
          ? <>我们按 LibriMix 的方法合成训练混音，语音仅来自 LibriSpeech 的两个干净子集 <code>train-clean-100</code> 和 <code>train-clean-360</code>，共 460 小时。</>
          : <>We used the LibriMix recipe to mix 460 hours of clean speech from just two LibriSpeech subsets, <code>train-clean-100</code> and <code>train-clean-360</code>.</>}</p>
        <p className="method-detail">{zh
          ? "构造训练标签时，先将每位说话人的参考语音分别编码为 token，再按各自开始说话的时间顺序拼接。"
          : "To form the training target, we encode each speaker’s reference audio separately and concatenate the token sequences in order of speech onset."}</p>
      </article>

      <div className="section-intro compact">
        <div>
          <p className="section-kicker">{zh ? "建模方式" : "Model comparison"}</p>
          <h3>{zh ? "与常见掩码法和回归法的比较" : "How SLM-SS compares with masking and regression"}</h3>
        </div>
      </div>
      <div className="table-scroll">
        <table className="academic-table comparison-table">
          <thead>
            <tr>
              <th scope="col">{zh ? "比较维度" : "Aspect"}</th>
              <th scope="col">{zh ? "常见掩码或回归模型" : "Typical masking or regression model"}</th>
              <th scope="col">{zh ? "SLM-SS · 单码本配置" : "SLM-SS with one codebook"}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, baseline, slm]) => (
              <tr key={label}><th scope="row">{label}</th><td>{baseline}</td><td>{slm}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="academic-note">{zh
        ? "模型会先读取整段录音，再逐路生成语音。一路重建完成后就可以试听。每路输出的时长取决于生成的 token 数量，波形可能与输入无法逐样本对齐。"
        : "The model reads the full recording before generating speech. You can listen to each track as soon as it is ready. The number of tokens determines each track’s duration, so the output may not align sample by sample with the input."}</p>
    </section>
  );
}
