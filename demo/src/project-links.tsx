import { useRef, useState } from "react";
import citations from "../assets/slm-ss.bib";

type Props = { zh: boolean; onLanguageChange: (zh: boolean) => void };
const papers = [
  { label: "T-ASLP 2027", url: "https://doi.org/10.1109/TASLPRO.2026.3751943" },
  { label: "ICASSP 2026", url: "https://doi.org/10.1109/ICASSP55912.2026.11463173" },
];
const entries = citations.trim().split(/\n+(?=@)/);

export function ProjectLinks({ zh, onLanguageChange }: Props) {
  const [index, setIndex] = useState(0);
  const bibtex = entries[index];
  const dialog = useRef<HTMLDialogElement>(null);
  const citation = useRef<HTMLElement>(null);
  const [status, setStatus] = useState<"idle" | "copied" | "selected">("idle");

  async function copyCitation() {
    try {
      await navigator.clipboard.writeText(bibtex);
      setStatus("copied");
    } catch {
      if (citation.current) window.getSelection()?.selectAllChildren(citation.current);
      setStatus("selected");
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
      <dialog ref={dialog} aria-labelledby="cite-title" className="citation-dialog" onClose={() => { setStatus("idle"); setIndex(0); }}>
        <div className="cite-heading">
          <h2 id="cite-title">{zh ? "引用论文" : "Cite SLM-SS"}</h2>
          <button type="button" aria-label={zh ? "关闭" : "Close"} onClick={() => dialog.current?.close()}>×</button>
        </div>
        <div className="paper-selector" role="group" aria-label={zh ? "选择论文" : "Choose a paper"}>
          {papers.map((item, i) => (
            <button type="button" key={item.url} aria-pressed={index === i}
              onClick={() => { setIndex(i); setStatus("idle"); }}>{item.label}</button>
          ))}
        </div>
        <a className="paper-doi" href={papers[index].url} target="_blank" rel="noopener noreferrer">
          {zh ? "在 IEEE Xplore 阅读" : "Read on IEEE Xplore"} ↗
        </a>
        <pre tabIndex={0}><code ref={citation} lang="en">{bibtex}</code></pre>
        <div className="citation-actions">
          <button type="button" className="copy-bib" onClick={copyCitation}>
            {status === "copied" ? (zh ? "已复制" : "Copied") : (zh ? "复制 BibTeX" : "Copy BibTeX")}
          </button>
          <a href="./slm-ss.bib" download="slm-ss.bib">{zh ? "下载两篇引用（.bib）" : "Download both (.bib)"}</a>
        </div>
        <div role="status">
          {status === "selected" && (zh ? "请按 Ctrl+C 或 ⌘C 复制选中的内容。" : "Press Ctrl+C or ⌘C to copy the selected text.")}
        </div>
      </dialog>
    </div>
  );
}
