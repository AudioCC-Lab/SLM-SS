import {readShard} from './weights.js';

function wavUrl(audio) {
  const size=audio.length*2;
  const view=new DataView(new ArrayBuffer(44+size));
  const tag=(start,word)=>{for(let i=0;i<word.length;i++) view.setUint8(start+i,word.charCodeAt(i));};
  tag(0,'RIFF'); view.setUint32(4,36+size,true); tag(8,'WAVEfmt ');
  view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,24000,true); view.setUint32(28,48000,true);
  view.setUint16(32,2,true);view.setUint16(34,16,true);
  tag(36,'data');view.setUint32(40,size,true);
  for(let i=0;i<audio.length;i++) view.setInt16(44+2*i,Math.min(32767,Math.max(-32768,Math.round(audio[i]*32768))),true);
  return URL.createObjectURL(new Blob([view.buffer],{type:'audio/wav'}));
}

async function prepare(file) {
  let decoded;
  try {
    decoded=await new OfflineAudioContext(1,1,16000).decodeAudioData(await file.arrayBuffer());
  } catch { throw Error('此浏览器无法解码这段音频，请换用 WAV 文件。'); }
  const count=Math.min(decoded.length,320000);
  if(count<32000) throw Error('请使用至少 2 秒的语音。');
  const out=new Float32Array(count);
  for(let ch=0;ch<decoded.numberOfChannels;ch++) {
    const a=decoded.getChannelData(ch);
    for(let i=0;i<count;i++) out[i]+=a[i]/decoded.numberOfChannels;
  }
  let peak=0,power=0;
  for(const s of out){peak=Math.max(peak,Math.abs(s));power+=s*s;}
  if(!Number.isFinite(peak)||power/count<1e-10) throw Error('音频无效或接近静音，请换一段录音。');
  for(let i=0;i<count;i++) out[i]=out[i]/(peak+1e-5)*0.5;
  return out;
}

export function browserEngine(workerCode,manifest) {
  let worker=null,loaded=false,abort=null,idle;
  const results=[];
  function release() {
    clearTimeout(idle);
    worker?.terminate();
    worker=null; loaded=false;
    const onStop=abort;
    abort=null;
    onStop?.(new Error('已停止本次分离。'));
  }
  function reset() { for (const url of results.splice(0)) URL.revokeObjectURL(url); }
  async function check() {
    if(!isSecureContext || !navigator.gpu) return false;
    const adapter = await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
    return Boolean(adapter && !adapter.info?.isFallbackAdapter);
  }
  function run(file,update) {
    reset(); clearTimeout(idle);
    const job={id:'local',filename:file.name,status:'running',stage:'preprocess',message:'正在读取音频',
      token_count:0,outputs:[],sealed_sources:[],decoding_sources:[],device:'webgpu'};
    const publish=()=>update({...job,outputs:[...job.outputs]});
    publish();
    return new Promise((resolve,reject)=>{
      let cancelled=false;
      const controller=new AbortController();
      const fail=error=>{
        if(cancelled)return;
        cancelled=true; abort=null;
        controller.abort();
        release();
        reject(error);
      };
      abort=fail;
      (async()=>{
        const audio=await prepare(file);
        if(cancelled)return;
        if(!worker) {
          const workerURL=URL.createObjectURL(new Blob([workerCode],{type:'text/javascript'}));
          worker=new Worker(workerURL);
          URL.revokeObjectURL(workerURL);
        }
        let index=0,done=0;
        const start=()=> {
          job.message='正在提取语音特征';
          job.stage='encode';
          publish();
          worker.postMessage({type:'separate',audio},[audio.buffer]);
        };
        // Prefetch at most three shards. The worker still ingests them in order.
        const pending = new Map();
        const load=async()=>{
          if(index===manifest.files.length) {
            loaded=true;
            return start();
          }
          const entry=manifest.files[index++];
          job.stage='load_model';
          job.message='正在载入量化后模型（FP16） · '+Math.round(done/1e6)+' / '+Math.round(manifest.bytes/1e6)+' MB';
          job.modelProgress=done/manifest.bytes;
          publish();
          for (const file of manifest.files.slice(index-1,index+2)) {
            if (!pending.has(file)) {
              pending.set(file,readShard(file,controller.signal).catch(fail));
            }
          }
          const bytes=await pending.get(entry);
          pending.delete(entry);
          if(cancelled)return;
          done+=entry.bytes;
          worker.postMessage({type:'shard',entry,buffer:bytes.buffer},[bytes.buffer]);
        };
        worker.onerror=e=>fail(Error(e.message||'浏览器无法启动 GPU 推理。'));
        worker.onmessage=({data})=>{
          if(cancelled)return;
          const {type,index,...info}=data;
          if(type==='ready'||type==='loaded'){load().catch(fail);return;}
          if(type==='error'){fail(Error(info.message));return;}
          if(type==='progress') {
            Object.assign(job,info);
            job.message=info.stage==='encode'?'正在提取语音特征':info.stage==='codec_decode'?'正在重建语音':'正在逐 token 生成';
          }
          if(type==='segment'){
            job.sealed_sources.push(index+1);job.decoding_sources.push(index+1);
          }
          if(type==='audio') {
            const url=wavUrl(info.samples); results.push(url);
            job.outputs.push({index,url,download_url:url,sample_rate:24000,label:'说话人 '+(index+1),token_count:info.count,partial:true});
            job.outputs.sort((a,b)=>a.index-b.index);
            job.decoding_sources=job.decoding_sources.filter(i=>i!==index+1);
          }
          if(type==='done') {
            job.status='completed';job.stage='complete';job.message='分离完成';
            job.speaker_count=job.outputs.length;job.elapsed_seconds=info.elapsed_seconds;
            job.outputs=job.outputs.map(o=>({...o,partial:false}));
            abort=null;idle=setTimeout(release,180000);
            worker.onerror=()=>release();
            worker.onmessage=null;
            resolve();
          }
          publish();
        };
        if(loaded) start();
        else worker.postMessage({type:'init'});
      })().catch(fail);
    });
  }
  return {check,run,release,reset,
    description:'首次分离从 Hugging Face 下载约 '+Math.round(manifest.bytes/1e6)+' MB，之后优先使用缓存',
    sample:async (path,signal)=>{
      const url = path==='/api/sample' ? './two-speaker.wav' : './three-speaker.wav';
      // A slow or interrupted Pages request must not block file input indefinitely.
      const read = async signal => {
        const response = await fetch(url,{signal});
        if (!response.ok) throw Error('无法读取示例');
        return response.blob();
      };
      try {
        return await read(AbortSignal.any([signal,AbortSignal.timeout(12000)]));
      } catch {
        signal.throwIfAborted();
        return read(signal);
      }
    }};
}
