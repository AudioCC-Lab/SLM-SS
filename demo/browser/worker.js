import {GPU} from './gpu.js';
import {encode} from './encoder.js';
import {generate} from './decoder.js';
import {decodeAudio} from './codec.js';

let g;
const emit = (message,transfer=[]) => postMessage(message,transfer);
async function separate(audio) {
  const started=performance.now();
  const stage = (name,info={}) => emit({type:'progress',stage:name,elapsed_seconds:(performance.now()-started)/1000,...info});
  stage('encode');
  const [features,frames] = await encode(g,audio);
  const arStart=performance.now();
  const segments=[];
  let error=null,lastUpdate=-100,arDone=false;
  const progress = (tokens,force=false) => {
    const now=performance.now();
    if (!force && now-lastUpdate<90) return;
    lastUpdate=now;
    const sc=tokens.filter(t=>t===4097).length;
    stage(arDone?'codec_decode':'autoregressive',{token_count:tokens.length,speaker_changes:sc,source_index:sc+1,
      token_tail:tokens.slice(-12),tokens_per_second:1000*tokens.length/Math.max(1,now-arStart)});
  };
  function onSegment(tokens,index) {
    if (segments[index]) return;
    emit({type:'segment',index});
    segments[index]=decodeAudio(g,tokens).then(samples=>{
      g.check();
      emit({type:'audio',index,count:tokens.length,samples},[samples.buffer]);
    }).catch(err=>{error=err;});
  }
  const tokens=await generate(g, features,frames, {
    maxSteps: Math.min(5500,Math.ceil(audio.length/16000*75*3*1.15)+32),
    onProgress: current=>{if(error)throw error;progress(current);},onSegment,
  });
  arDone=true;
  progress(tokens,true);
  const split=[[]];
  for(const id of tokens) {
    if(id===4097) split.push([]);
    else if(id>=0 && id<4096) split.at(-1).push(id);
  }
  if(split.length<2||split.length>3||split.some(s=>!s.length)) throw Error('没有生成完整的两路或三路语音，请换一段多人录音。');
  split.forEach(onSegment);
  await Promise.all(segments);
  if(error) throw error;
  await g.sync();
  g.clearTemp();
  emit({type:'done',elapsed_seconds:(performance.now()-started)/1000});
}
self.onmessage=async ({data})=>{
  try {
    if(data.type==='init') {
      const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});
      if(!adapter || adapter.info?.isFallbackAdapter) throw Error('浏览器没有找到可用的硬件 GPU。请开启硬件加速并重新打开网页。');
      const device=await adapter.requestDevice();
      g=new GPU(device);
      emit({type:'ready'});
    } else if(data.type==='shard') {
      for(const [name,offset,length] of data.entry.items){
        g.weights.set(name,g.raw(new Uint8Array(data.buffer,offset,length)));
      }
      await g.sync();
      emit({type:'loaded'});
    } else if(data.type==='separate') {
      await separate(data.audio);
    }
  } catch(e) {
    console.error(e);
    emit({type:'error',message:g?.error?.message || e.message || String(e)});
  }
};
