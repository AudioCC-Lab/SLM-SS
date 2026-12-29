export function MethodPanel() {
  return (
    <section className="academic-section" aria-labelledby="method-title">
      <div className="section-intro">
        <div><p className="section-kicker">方法说明</p><h2 id="method-title">单码本语音分离的条件生成过程</h2></div>
        <p>本页对应当前演示使用的 WavTokenizer / l-s 配置。</p>
      </div>

      <article className="paper-reference" aria-labelledby="paper-reference-title">
        <div className="paper-reference-meta">
          <p className="section-kicker">论文原文</p>
          <span className="paper-status">IEEE T-ASLP · 2027</span>
        </div>
        <h3 id="paper-reference-title">SLM-SS: Token-Based Speech Separation with Speech Language Models</h3>
        <p className="paper-authors">Chenda Li, Tianhua Li, Yiming Chen, Wei Wang, Jiahe Wang, Xin Zhou, Yanmin Qian</p>
        <p className="paper-affiliation">上海交通大学 · IEEE T-ASLP · Vol. 35, pp. 298–312, 2027</p>
        <nav className="paper-links" aria-label="论文原文链接">
          <a href="https://doi.org/10.1109/TASLPRO.2026.3751943" target="_blank" rel="noopener noreferrer">IEEE 正式版<span aria-hidden="true">↗</span></a>
          <a href="https://arxiv.org/pdf/2610.27785" target="_blank" rel="noopener noreferrer">arXiv PDF<span aria-hidden="true">↗</span></a>
        </nav>
      </article>

      <div className="method-flow" aria-label="混合波形经 WavLM、AR decoder、序列分段与 WavTokenizer 得到各说话人波形">
        <div><span>输入</span><strong>混合语音</strong><small>16 kHz · 单声道</small></div><b aria-hidden="true">→</b>
        <div><span>连续表征</span><strong>WavLM-Large</strong><small>多层特征加权融合</small></div><b aria-hidden="true">→</b>
        <div className="flow-emphasis"><span>条件生成</span><strong>AR decoder</strong><small>交叉注意力 · 10 层</small></div><b aria-hidden="true">→</b>
        <div><span>声源组织</span><strong>SOT 序列分段</strong><small>以 &lt;SC&gt; 区分声源</small></div><b aria-hidden="true">→</b>
        <div><span>波形重建</span><strong>WavTokenizer</strong><small>各路输出 · 24 kHz</small></div>
      </div>

      <div className="method-columns">
        <article>
          <h3><span>01</span> 混合语音提供连续条件</h3>
          <p>输入波形直接进入 WavLM，不先量化成 codec token。编码器融合各层特征，得到混合语音表征 H<sub>mix</sub>，供解码器通过交叉注意力读取。</p>
          <p className="method-detail">WavLM 由预训练权重初始化并微调；AR decoder 沿用 Whisper 风格结构，从头训练。</p>
        </article>
        <article>
          <h3><span>02</span> 自回归预测离散声学序列</h3>
          <p>每一步根据 H<sub>mix</sub> 和已生成的历史 token 预测下一枚码字。训练使用 teacher forcing 和交叉熵；推理时使用模型自身的生成历史。</p>
          <div className="academic-equation" aria-label="在混合语音条件下，输出序列的概率分解为各步下一枚 token 的条件概率之积">
            <i>p</i>(O | H<sub>mix</sub>) = <span className="math-product"><sup>N</sup>∏<sub>n=1</sub></span> <i>p</i>(o<sub>n</sub> | o<sub>&lt;n</sub>, H<sub>mix</sub>)
          </div>
          <p className="method-detail">O 为完整输出序列，o<sub>n</sub> 为第 n 枚 token，N 为序列长度。</p>
        </article>
      </div>

      <article className="serialization-section">
        <div><p className="section-kicker">序列组织</p><h3>一条序列承载两到三个声源</h3><p>下图是三人场景的结构示意；两人场景只有一个 &lt;SC&gt;。</p></div>
        <div className="sequence-example" aria-label="SOS，说话人一 token，SC，说话人二 token，SC，说话人三 token，EOS">
          <b>&lt;SOS&gt;</b><span className="source-segment source-1">说话人 1 · codec tokens</span><b className="sc">&lt;SC&gt;</b><span className="source-segment source-2">说话人 2 · codec tokens</span><b className="sc">&lt;SC&gt;</b><span className="source-segment source-3">说话人 3 · codec tokens</span><b>&lt;EOS&gt;</b>
        </div>
        <div className="sequence-legend"><span><b>4096</b> 声学码字</span><span><b>75 Hz</b> 每秒 token 数</span><span><b>&lt;SC&gt;</b> 说话人边界</span><span><b>&lt;EOS&gt;</b> 序列结束</span></div>
        <p className="method-detail">训练标签由各单说话人参考语音的 codec 序列按起始时间顺序拼接。</p>
      </article>

      <div className="section-intro compact"><div><p className="section-kicker">建模方式</p><h3>与典型掩码 / 回归式分离的区别</h3></div></div>
      <div className="table-scroll">
        <table className="academic-table comparison-table">
          <thead><tr><th scope="col">比较维度</th><th scope="col">典型掩码 / 回归模型</th><th scope="col">SLM-SS · 当前单码本配置</th></tr></thead>
          <tbody>
            <tr><th scope="row">预测对象</th><td>掩码、频谱、时域表征或波形</td><td>离散 codec token</td></tr>
            <tr><th scope="row">训练目标</th><td>常用信号重建损失，如 SI-SDR</td><td>下一枚 token 的交叉熵</td></tr>
            <tr><th scope="row">生成过程</th><td>通常并行估计整段输出</td><td>自回归生成，&lt;EOS&gt; 决定长度</td></tr>
            <tr><th scope="row">声源组织</th><td>常用独立输出头与 PIT</td><td>SOT 序列，以 &lt;SC&gt; 划分声源</td></tr>
            <tr><th scope="row">波形还原</th><td>掩码应用或回归解码器</td><td>预训练 WavTokenizer decoder</td></tr>
          </tbody>
        </table>
      </div>
      <p className="academic-note">当前模型读取整段混合语音，属于离线推理；逐路发布结果不等同于因果流式分离。输出长度由生成序列决定，不保证与输入逐样本对齐。</p>
    </section>
  );
}
