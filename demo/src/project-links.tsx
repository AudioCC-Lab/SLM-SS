import { useRef, useState } from "react";
import citations from "../assets/slm-ss.bib";

type Props = { zh: boolean; onLanguageChange: (zh: boolean) => void };
const papers = [
  { label: "T-ASLP 2027", url: "https://doi.org/10.1109/TASLPRO.2026.3751943" },
  { label: "ICASSP 2026", url: "https://doi.org/10.1109/ICASSP55912.2026.11463173" },
];
const entries = citations.trim().split(/\n+(?=@)/);

export function ProjectLinks({ zh, onLanguageChange }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [copied, setCopied] = useState<number | null>(null);
  const [manual, setManual] = useState(false);

  async function copyCitation(index: number) {
    try {
      await navigator.clipboard.writeText(entries[index]);
      setCopied(index);
      setManual(false);
    } catch {
      const code = dialog.current?.querySelectorAll("code")[index];
      if (code) window.getSelection()?.selectAllChildren(code);
      setCopied(null);
      setManual(true);
    }
  }

  return (
    <div className="project-links">
      <a href="https://github.com/AudioCC-Lab/SLM-SS" target="_blank" rel="noopener noreferrer">GitHub <span aria-hidden="true">↗</span></a>
      <a href={papers[0].url} target="_blank" rel="noopener noreferrer">{zh ? "论文" : "Paper"} <span aria-hidden="true">↗</span></a>
      <button type="button" className="cite-button" aria-haspopup="dialog" onClick={() => dialog.current?.showModal()}>BibTeX</button>
      <div className="language-switch" role="group" aria-label={zh ? "界面语言" : "Language"}>
        <button type="button" lang="en" aria-pressed={!zh} onClick={() => onLanguageChange(false)}>EN</button>
        <button type="button" lang="zh-CN" aria-pressed={zh} onClick={() => onLanguageChange(true)}>中文</button>
      </div>
      <dialog ref={dialog} aria-labelledby="cite-title" className="citation-dialog" onClose={() => { setCopied(null); setManual(false); }}>
        <div className="cite-heading">
          <h2 id="cite-title">{zh ? "引用论文" : "Cite SLM-SS"}</h2>
          <a href="./slm-ss.bib" download="slm-ss.bib">{zh ? "下载两篇引用（.bib）" : "Download both (.bib)"}</a>
          <button type="button" aria-label={zh ? "关闭" : "Close"} onClick={() => dialog.current?.close()}>×</button>
        </div>
        <div role="status">
          {manual && (zh ? "请按 Ctrl+C 或 ⌘C 复制选中的内容。" : "Press Ctrl+C or ⌘C to copy the selected text.")}
        </div>
        {papers.map((paper, index) => (
          <section className="citation-entry" key={paper.url} aria-label={paper.label}>
            <div className="citation-actions">
              <h3><a className="paper-doi" href={paper.url} target="_blank" rel="noopener noreferrer">
                {paper.label} <span aria-hidden="true">↗</span>
              </a></h3>
              <button type="button" className="copy-bib" onClick={() => copyCitation(index)} aria-live="polite">
                {copied === index ? (zh ? "已复制" : "Copied") : (zh ? "复制 BibTeX" : "Copy BibTeX")}
              </button>
            </div>
            <pre tabIndex={0}><code lang="en">{entries[index]}</code></pre>
          </section>
        ))}
      </dialog>
    </div>
  );
}
