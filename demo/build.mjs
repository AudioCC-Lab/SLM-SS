/** Rebuild the local Python UI or the static GitHub Pages version. */
import {build} from 'esbuild';
import {createHash} from 'node:crypto';
import * as fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
process.chdir(fileURLToPath(new URL('.',import.meta.url)));
const hosted = process.argv.includes('--pages');
const out = hosted ? 'pages' : 'web';
await fs.mkdir(out,{recursive:true});
const compile = async config => (await build({
  ...config, bundle:true, minify:true, target:'es2022', format:'iife',
  loader:{'.bib':'text'}, write:false, jsx:'automatic', define:{'process.env.NODE_ENV':'"production"'}
})).outputFiles[0].text;

let source = "import {createRoot} from 'react-dom/client'; import Home from './src/page';\n";
if (hosted) {
  const worker = await compile({entryPoints:['browser/worker.js']});
  source += "import {browserEngine} from './browser/runtime.js'; import manifest from './browser/manifest.json';\n";
  source += 'const engine = browserEngine('+JSON.stringify(worker)+', manifest);\n';
  await fs.copyFile('../examples/2mix/mixture.wav',out+'/two-speaker.wav');
  await fs.writeFile(out+'/.nojekyll','');
} else {
  source += 'const engine = undefined;\n';
}
source += "createRoot(document.getElementById('root')).render(<Home browser={engine}/>);";
const js = await compile({stdin:{contents:source,resolveDir:process.cwd(),loader:'tsx'}});
await fs.writeFile(out+'/demo.js',js);
const css = await fs.readFile('src/globals.css');
await fs.writeFile(out+'/style.css',css);
const version = createHash('sha256').update(js).update(css).digest('hex').slice(0,12);
await fs.cp('assets',out,{recursive:true});
const origins = hosted ? 'https://huggingface.co https://*.hf.co https://*.huggingface.co' : '';
const html = `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; worker-src blob:; media-src 'self' blob: data:; connect-src 'self' ${origins} data: blob:; base-uri 'none'; form-action 'none'">
<title>SLM-SS · ${hosted?'WebGPU':'PyTorch'} Speech Separation</title>
<link rel="icon" href="./favicon.svg"><link rel="stylesheet" href="./style.css?v=${version}">
<script src="./demo.js?v=${version}" defer></script></head>
<body><div id="root"></div><noscript>Enable JavaScript to use this demo.</noscript></body></html>\n`;
await fs.writeFile(out+'/index.html',html);
