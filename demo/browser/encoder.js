// WavLM Large, using the exact layer order of _SeparatorModel.wavlm_encode.
// All intermediate frames are time-major. There is no padded audio batch.
const gelu = `
fn gelu(x:vec4f) -> vec4f {
  let z = abs(x) * 0.70710678118;
  let t = 1.0 / (vec4f(1.0) + 0.3275911 * z);
  let e = ((((1.061405429*t-vec4f(1.453152027))*t+vec4f(1.421413741))*t
             -vec4f(0.284496736))*t+vec4f(0.254829592))*t*exp(-z*z);
  return 0.5*x*(vec4f(1.0) + sign(x)*(vec4f(1.0)-e));
}`;

// First filters take ten consecutive scalar samples each, with a stride of 5.
const rawConv = `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) row:vec3u, @builtin(local_invocation_index) lane:u32) {
  var v = vec4f(0.0);
  for (var k=0u; k<10u; k++) {
    v += x[row.x*5u+k] * w[k*128u+lane];
  }
  y[row.x*128u+lane] = v;
}`;

// Fp32LayerNorm and GELU follow every feature extraction convolution.
// Use two reductions and update the original buffer in-place: a 20 s clip
// already occupies 125 MiB at the output of the first convolution.
const convNorm = gelu + `
@group(0) @binding(0) var<storage,read_write> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> scale:array<vec4f>;
@group(0) @binding(2) var<storage,read> bias:array<vec4f>;
var<workgroup> sums:array<f32,128>;
fn average(lane:u32, v:vec4f) -> f32 {
  sums[lane]=dot(v,vec4f(1.0));
  workgroupBarrier();
  for(var s=64u; s>0u; s>>=1u) {
    if(lane<s){ sums[lane]+=sums[lane+s]; }
    workgroupBarrier();
  }
  let avg=sums[0]*(1.0/512.0);
  workgroupBarrier();
  return avg;
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) row:vec3u,@builtin(local_invocation_index) lane:u32){
  let i=row.x*128u+lane;
  let v=x[i];
  let centered=v-vec4f(average(lane,v));
  let inv=inverseSqrt(average(lane,centered*centered)+1e-5);
  x[i]=gelu(centered*inv*scale[lane]+bias[lane]);
}`;

// Implicit convolution GEMM. A workgroup produces a tile of 32 time steps
// and 32 output channels without materialising an im2col matrix. For the
// positional convolution z indexes 16 groups of 64 channels and the fused
// epilogue implements SamePad(128), GELU and the residual connection.
function convolution(kernel) {
  const pos=kernel===128;
  const width=pos?64:512, out4=width/4, stride4=pos?256:128;
  return (pos?gelu:"")+`
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec2u>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
${pos?"@group(0) @binding(3) var<storage,read> bias:array<vec4f>;":""}
@group(0) @binding(${pos?4:3}) var<storage,read> p:array<u32>;
var<workgroup> a:array<vec4f,256>;
var<workgroup> b:array<vec4f,256>;
fn store(t:u32,col:u32,v:vec4f) {
  if(t<p[0]) {
    let i=t*${stride4}u+col;
    y[i]=${pos?"x[i]+gelu(v+bias[col])":"v"};
  }
}
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_id) l:vec3u) {
  let col=gid.x*8u+l.x;
  let t=gid.y*32u+l.y;
  var s0=vec4f(0.0); var s1=vec4f(0.0);
  var s2=vec4f(0.0); var s3=vec4f(0.0);
  for(var base=0u; base<${kernel*width}u; base+=32u) {
    let tap=base/${width}u;
    let ch=(base%${width}u)/4u+l.x+gid.z*${out4}u;
    for(var i=0u; i<4u; i++){
      let row=l.y+8u*i;
      let n=gid.y*32u+row;
      let at=${pos?"n+tap-64u":"2u*n+tap"};
      var value=vec4f(0.0);
      if(${pos?"at<p[0]":"n<p[0]"}){ value=x[at*${stride4}u+ch]; }
      a[row*8u+l.x]=value;
      let packed=w[(gid.z*${kernel*width}u+base+row)*${out4}u+col];
      b[row*8u+l.x]=vec4f(unpack2x16float(packed.x),unpack2x16float(packed.y));
    }
    workgroupBarrier();
    for(var h=0u; h<8u; h++) {
      let j=h*32u+l.x;
      let w0=b[j]; let w1=b[j+8u]; let w2=b[j+16u]; let w3=b[j+24u];
      let idx=l.y*8u+h;
      let a0=a[idx]; let a1=a[idx+64u]; let a2=a[idx+128u]; let a3=a[idx+192u];
      s0+=a0.x*w0+a0.y*w1+a0.z*w2+a0.w*w3;
      s1+=a1.x*w0+a1.y*w1+a1.z*w2+a1.w*w3;
      s2+=a2.x*w0+a2.y*w1+a2.z*w2+a2.w*w3;
      s3+=a3.x*w0+a3.y*w1+a3.z*w2+a3.w*w3;
    }
    workgroupBarrier();
  }
  let j=gid.z*${out4}u+col;
  store(t,j,s0); store(t+8u,j,s1); store(t+16u,j,s2); store(t+24u,j,s3);
}`;
}

// The GRU-style gate uses the normalized layer input *before* Q projection.
const gateShader = `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3u) {
  let i=gid.x;
  if(i>=arrayLength(&y)){return;}
  var a=w[128]; var b=w[129];
  for(var j=0u;j<64u;j+=4u){
    let v=x[i*16u+j/4u];
    a+=dot(v,vec4f(w[j],w[j+1u],w[j+2u],w[j+3u]));
    b+=dot(v,vec4f(w[j+64u],w[j+65u],w[j+66u],w[j+67u]));
  }
  y[i]=(w[130u+i%16u]/(1.0+exp(-b))-1.0)/(1.0+exp(-a))+2.0;
}`;

// One query/head per workgroup. Keep only a row of logits in shared memory,
// with the common, ungated relative position table reused across all layers.
const attentionShader = `
@group(0) @binding(0) var<storage,read> q:array<vec4f>;
@group(0) @binding(1) var<storage,read> k:array<vec4f>;
@group(0) @binding(2) var<storage,read> v:array<vec4f>;
@group(0) @binding(3) var<storage,read> gate:array<f32>;
@group(0) @binding(4) var<storage,read> rel:array<f32>;
@group(0) @binding(5) var<storage,read_write> y:array<vec4f>;
@group(0) @binding(6) var<storage,read> p:array<u32>;
var<workgroup> scores:array<f32,1024>;
var<workgroup> sums:array<f32,128>;
var<workgroup> values:array<vec4f,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
  let row=gid.x/16u;
  let h=gid.x%16u;
  let frames=p[0];
  var mx=-3.4e38;
  for(var t=lane; t<frames; t+=128u) {
    var product=0.0;
    for(var j=0u;j<16u;j++) {
      product+=dot(q[gid.x*16u+j],k[t*256u+h*16u+j]);
    }
    let score=product*0.125+gate[gid.x]*rel[h*1999u+999u+t-row];
    scores[t]=score;
    mx=max(mx,score);
  }
  sums[lane]=mx;
  workgroupBarrier();
  for(var i=64u;i>0u;i>>=1u) {
    if(lane<i){ sums[lane]=max(sums[lane],sums[lane+i]); }
    workgroupBarrier();
  }
  let peak=sums[0];
  var total=0.0;
  for(var t=lane; t<frames; t+=128u) {
    let prob=exp(scores[t]-peak);
    scores[t]=prob;
    total+=prob;
  }
  workgroupBarrier();
  sums[lane]=total;
  workgroupBarrier();
  for(var i=64u;i>0u;i>>=1u) {
    if(lane<i){ sums[lane]+=sums[lane+i]; }
    workgroupBarrier();
  }
  var acc=vec4f(0.0);
  let dim=lane%16u;
  for(var t=lane/16u; t<frames; t+=8u) {
    acc+=scores[t]*v[t*256u+h*16u+dim];
  }
  values[lane]=acc;
  workgroupBarrier();
  if(lane<16u){
    var result=values[lane];
    for(var i=16u;i<128u;i+=16u){ result+=values[i+lane]; }
    y[gid.x*16u+lane]=result/sums[0];
  }
}`;

const mixShader = `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
@group(0) @binding(3) var<storage,read> p:array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) i:vec3u){
  let s=x[i.x]*w[p[0]];
  if(p[0]==0u){ y[i.x]=s; } else { y[i.x]+=s; }
}`;

const convolutions = { 2:convolution(2), 3:convolution(3), 128:convolution(128) };

function layer(g, x, frames, index) {
  const base="e.l"+index+".";
  function norm(src, name) {
    return g.norm(src,base+name+".w",base+name+".b",frames,1024);
  }
  function project(src, name, residual=null, k=1024, n=1024, act="") {
    return g.linear(src,base+name+".w",base+name+".b",frames,k,n,act,residual);
  }
  const z=norm(x,"ln1");
  const gate=g.buf(frames*16);
  g.run("e.gate",gateShader,[z,base+"gate",gate],Math.ceil(frames/4));
  const q=project(z,"q"), k=project(z,"k"), v=project(z,"v");
  g.free(z);
  const context=g.buf(frames*1024);
  g.run("e.attn",attentionShader,[q,k,v,gate,"e.rel",context],frames*16,1,1,[frames]);
  g.free(q,k,v,gate);
  const attn=project(context,"out",x);
  g.free(context,x);
  const ff=norm(attn,"ln2");
  const hidden=project(ff,"fc1",null,1024,4096,"gelu");
  g.free(ff);
  const y=project(hidden,"fc2",attn,4096);
  g.free(hidden,attn);
  return y;
}

/** Encode a 16 kHz mono Float32Array, already scaled to peak 0.5. */
export async function encode(g, audio) {
  if (audio.length<400 || audio.length>320000) throw Error("WavLM 音频长度超出支持范围");
  let frames=audio.length, x=g.upload(audio);
  for(let i=0;i<7;i++){
    const name="e.conv"+i;
    const kernel=i===0?10:i<=4?3:2;
    frames=Math.floor((frames-kernel)/(i===0?5:2))+1;
    const y=g.buf(frames*512);
    if (i===0) g.run("e.raw",rawConv,[x,name,y],frames);
    else g.run("e.conv"+kernel,convolutions[kernel],[x,name,y],16,Math.ceil(frames/32),1,[frames]);
    g.free(x);
    g.run("e.convNorm",convNorm,[y,name+".norm.w",name+".norm.b"],frames);
    x=y;
    if (i<3) await g.sync();
  }
  const input=g.norm(x,"e.norm.w","e.norm.b",frames,512);
  g.free(x);
  const projected=g.linear(input,"e.proj.w","e.proj.b",frames,512,1024);
  g.free(input);
  x=g.buf(frames*1024);
  g.run("e.pos",convolutions[128],[projected,"e.pos",x,"e.pos.b"],2,Math.ceil(frames/32),16,[frames]);
  g.free(projected);
  const mixed=g.buf(frames*1024);
  // Initial features and all 24 layers enter the learned scalar mixture.
  for(let i=0;i<=24;i++){
    if(i>0) x=layer(g,x,frames,i-1);
    g.run("e.mix",mixShader,[x,"e.mix",mixed],frames,1,1,[i]);
    if(i%4===0) await g.sync();
  }
  g.free(x);
  const out=g.linear(mixed,"e.out.w",null,frames,1024,512);
  g.free(mixed);
  const features=g.norm(out,"e.outNorm.w",null,frames,512);
  g.free(out);
  return [features,frames];
}
