// The l_s TextDecoder uses tied input/output embeddings, ten pre-norm
// blocks, 16 attention heads and 32 channels per head. There are no adapters.
const BEAMS=10, WIDTH=512, VOCAB=4099, SOS=4096, SC=4097, EOS=4098;
const HEADER=3+BEAMS;

// state = step, encoder length, cache capacity, ten input IDs, then ten
// rows of past KV slot IDs. At time t, each path has exactly t+1 slots.
const EMBED=`
@group(0) @binding(0) var<storage,read> token:array<u32>;
@group(0) @binding(1) var<storage,read> pos:array<u32>;
@group(0) @binding(2) var<storage,read> state:array<u32>;
@group(0) @binding(3) var<storage,read_write> x:array<vec2f>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  let t=state[3u+i/256u];
  x[i]=unpack2x16float(token[t*256u+i%256u])+unpack2x16float(pos[state[0]*256u+i%256u]);
}`;

// KV slots are immutable. After beam branching, copy only small indices
// on the host. Earlier keys and values stay in their original GPU slots.
const APPEND_KV=`
@group(0) @binding(0) var<storage,read> qkv:array<vec2f>;
@group(0) @binding(1) var<storage,read> state:array<u32>;
@group(0) @binding(2) var<storage,read_write> kv:array<u32>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3u) {
  let b=id.x/512u;
  let j=id.x%512u;
  let h=(j%256u)/16u;
  let idx=((h*10u+b)*state[2]+state[0])*32u+(j/256u)*16u+j%16u;
  kv[idx]=pack2x16float(qkv[b*768u+256u+j]);
}`;

// One workgroup owns one (beam,head). The per-head score scratch is
// storage-backed so even a long utterance fits 16 KiB workgroup limits.
function attention(cross) {
  return `
@group(0) @binding(0) var<storage,read> q:array<vec4f>;
@group(0) @binding(1) var<storage,read> kv:array<${cross?'vec4f':'vec2u'}>;
@group(0) @binding(2) var<storage,read> state:array<u32>;
@group(0) @binding(3) var<storage,read_write> scores:array<f32>;
@group(0) @binding(4) var<storage,read_write> out:array<vec4f>;
var<workgroup> partial:array<f32,128>;
var<workgroup> values:array<vec4f,128>;
fn keyOffset(b:u32, h:u32, t:u32)->u32 {
  ${cross?'return t*256u+h*8u;':`
  let slot=state[13u+b*(state[0]+1u)+t];
  return (h*10u*state[2]+slot)*16u;`}
}
fn loadKV(i:u32)->vec4f {
  ${cross?'return kv[i];':`
  let w=kv[i];
  return vec4f(unpack2x16float(w.x),unpack2x16float(w.y));`}
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) gid:vec3u, @builtin(local_invocation_index) i:u32) {
  let b=gid.x/16u;
  let h=gid.x%16u;
  let n=${cross?'state[1]':'state[0]+1u'};
  let base=gid.x*n;
  let qbase=b*${cross?'128u':'384u'}+h*8u;
  var peak=-3.4e38;
  for(var t=i;t<n;t+=128u) {
    let off=keyOffset(b,h,t);
    var s=0.0;
    for(var j=0u;j<8u;j++){ s+=dot(q[qbase+j],loadKV(off+j)); }
    s*=0.1767766952966369;
    scores[base+t]=s;
    peak=max(s,peak);
  }
  partial[i]=peak;
  workgroupBarrier();
  for(var k=64u;k>0u;k/=2u) {
    if(i<k){partial[i]=max(partial[i],partial[i+k]);}
    workgroupBarrier();
  }
  let maximum=partial[0];
  workgroupBarrier();
  var denom=0.0;
  for(var t=i;t<n;t+=128u) {
    let w=exp(scores[base+t]-maximum);
    denom+=w;
    scores[base+t]=w;
  }
  storageBarrier();
  partial[i]=denom;
  workgroupBarrier();
  for(var k=64u;k>0u;k/=2u) {
    if(i<k){partial[i]+=partial[i+k];}
    workgroupBarrier();
  }
  // Each group of eight lanes handles one 32-channel value vector.
  var acc=vec4f(0);
  for(var t=i/8u;t<n;t+=16u) {
    let voff=keyOffset(b,h,t)+${cross?'128u':'8u'}+i%8u;
    acc+=scores[base+t]*loadKV(voff);
  }
  values[i]=acc;
  workgroupBarrier();
  for(var k=64u;k>=8u;k/=2u) {
    if(i<k){values[i]+=values[i+k];}
    workgroupBarrier();
  }
  if(i<8u){out[gid.x*8u+i]=values[i]/partial[0];}
}`;
}
const SELF=attention(false), CROSS=attention(true);

function transformer(g, state, blocks, scratch) {
  const norm=(x,name)=>g.norm(x,name+'.w',name+'.b',BEAMS,WIDTH);
  const linear=(x,name,n=WIDTH,k=WIDTH,act='',residual=null)=>
    g.linear(x,name+'.w',name+'.b',BEAMS,k,n,act,residual);
  let x=g.buf(BEAMS*WIDTH);
  g.run('d.embed',EMBED,['d.token','d.pos',state,x],20);
  for(const {name,selfKV,crossKV} of blocks) {
    const a=norm(x,name+'ln1');
    const qkv=linear(a,name+'qkv',3*WIDTH);
    g.free(a);
    g.run('d.append',APPEND_KV,[qkv,state,selfKV],40);
    const self=g.buf(BEAMS*WIDTH);
    g.run('d.self',SELF,[qkv,selfKV,state,scratch,self],BEAMS*16);
    g.free(qkv);
    const y=linear(self,name+'selfOut',WIDTH,WIDTH,'',x);
    g.free(x,self);
    const c=norm(y,name+'ln2');
    const query=linear(c,name+'cq');
    g.free(c);
    const cross=g.buf(BEAMS*WIDTH);
    g.run('d.cross',CROSS,[query,crossKV,state,scratch,cross],BEAMS*16);
    g.free(query);
    const z=linear(cross,name+'crossOut',WIDTH,WIDTH,'',y);
    g.free(y,cross);
    const f=norm(z,name+'ln3');
    const h=linear(f,name+'fc1',2048,WIDTH,'gelu');
    g.free(f);
    x=linear(h,name+'fc2',WIDTH,2048,'',z);
    g.free(z,h);
  }
  const final=norm(x,'d.ln');
  g.free(x);
  const logits=g.linear(final,'d.token',null,BEAMS,WIDTH,VOCAB);
  g.free(final);
  return logits;
}

function candidates(logits, beams) {
  const best=[];
  const ids=new Int32Array(BEAMS+1);
  const values=new Float32Array(BEAMS+1);
  // At step zero all ten beams have identical prefixes and probabilities.
  for(let b=0;b<beams.length;b++){
    const {tokens,score,changes}=beams[b];
    const last=tokens.at(-1)??SOS;
    const row=logits.subarray(b*VOCAB,(b+1)*VOCAB);
    row[SOS]=-Infinity;
    if(!changes || last>=SOS) row[EOS]=-Infinity;
    if(changes>=2 || last>=SOS) row[SC]=-Infinity;
    if(tokens.length>=5 && tokens.slice(-5).every(t=>t===last)) row[last]=-Infinity;
    values.fill(-Infinity);
    for(let t=0;t<VOCAB;t++){
      const v=row[t];
      if(v<=values[BEAMS]) continue;
      let n=BEAMS;
      while(n>0 && v>values[n-1]){
        values[n]=values[n-1];ids[n]=ids[n-1];n--;
      }
      values[n]=v;ids[n]=t;
    }
    let sum=0;
    for(let t=0;t<VOCAB;t++) sum+=Math.exp(row[t]-values[0]);
    if(!Number.isFinite(sum)) throw Error('解码出现非有限数值，无法计算候选概率。');
    const lse=Math.log(sum);
    for(let j=0;j<=BEAMS;j++){
      best.push({parent:b,id:ids[j],score:score+Math.fround(values[j]-values[0]-lse)});
    }
  }
  return best.sort((a,b)=>b.score-a.score);
}

function periodic(tokens) {
  const n=tokens.length;
  for(let period=1;period<=32 && 6*period<=n;period++){
    let j=n-1;
    while(j>=n-5*period && tokens[j]===tokens[j-period]) j--;
    if(j<n-5*period) return true;
  }
  return false;
}

function samePrefix(a,b,end) {
  if(b.length<=end) return false;
  for(let i=0;i<=end;i++) if(a[i]!==b[i]) return false;
  return true;
}

// Callback arrays contain only generated IDs, with no SOS/EOS. A sealed
// source is safe to reconstruct once *all* live and finished paths agree.
export async function generate(g,features,frames,options={}) {
  const {maxSteps=5500,onProgress,onSegment,onLogits}=options;
  if(!Number.isInteger(maxSteps)||maxSteps<1||maxSteps>5500||frames<1)
    throw Error('音频长度超出解码范围。');
  const blocks=[];
  const state=g.buf(HEADER+maxSteps*BEAMS);
  const scratch=g.buf(16*BEAMS*Math.max(maxSteps,frames));
  let prev=new Uint32Array(HEADER+BEAMS*maxSteps);
  let next=new Uint32Array(prev.length);
  let beams=[{tokens:[],score:0,changes:0}];
  const finished=[];
  let sealed=0,begin=0;
  try {
    for(let i=0;i<10;i++) {
      const name='d.l'+i+'.';
      const crossKV=g.linear(features,name+'ckv.w',name+'ckv.b',frames,WIDTH,2*WIDTH);
      const selfKV=g.buf(maxSteps*BEAMS*WIDTH);
      blocks.push({name,selfKV,crossKV});
    }
    for(let step=0;step<maxSteps;step++){
      next[0]=step;next[1]=frames;next[2]=maxSteps;
      for(let b=0;b<BEAMS;b++){
        const path=beams[b]??beams[0];
        next[3+b]=path.tokens.at(-1)??SOS;
        const offset=HEADER+b*(step+1);
        if(step) {
          const old=HEADER+path.parent*step;
          next.set(prev.subarray(old,old+step),offset);
        }
        next[offset+step]=b*maxSteps+step;
      }
      g.d.queue.writeBuffer(state,0,next.subarray(0,HEADER+BEAMS*(step+1)));
      [prev,next]=[next,prev];
      const output=transformer(g,state,blocks,scratch);
      const logits=await g.read(output,BEAMS*VOCAB);
      g.free(output);
      onLogits?.(logits,step);
      const live=[];
      for(const {parent,id,score} of candidates(logits,beams)){
        const path=beams[parent];
        if(id===EOS){
          if(finished.length<BEAMS) finished.push({tokens:path.tokens,score:score/path.tokens.length});
          continue;
        }
        live.push({tokens:path.tokens.concat(id),parent,score:Math.fround(score),changes:path.changes+(id===SC?1:0)});
        if(live.length===BEAMS) break;
      }
      beams=live;
      const leader=beams[0].tokens;
      while(beams[0].changes>sealed) {
        const end=leader.indexOf(SC,begin);
        if(!beams.concat(finished).every(p=>samePrefix(leader,p.tokens,end))) break;
        onSegment?.(leader.slice(begin,end),sealed);
        sealed++;
        begin=end+1;
      }
      if(leader.length%8===0 || leader.at(-1)===SC) onProgress?.(leader);
      if(finished.length===BEAMS) break;
      if(periodic(leader)){
        if(finished.length) break;
        throw Error('生成的语音出现重复，请尝试其他片段。');
      }
    }
    if(!finished.length) throw Error('已达生成长度上限，未检测到语音结束标记。请缩短音频再试。');
    const best=finished.sort((a,b)=>b.score-a.score)[0].tokens;
    onProgress?.(best);
    for(let i=begin;i<=best.length;i++){
      if(i===best.length || best[i]===SC){
        if(i===begin || sealed>=3) throw Error('分离得到的说话人片段无效。');
        onSegment?.(best.slice(begin,i),sealed);
        sealed++;
        begin=i+1;
      }
    }
    return best;
  } finally {
    g.free(state,scratch);
    for(const {selfKV,crossKV} of blocks) g.free(selfKV,crossKV);
    g.flush();
  }
}
