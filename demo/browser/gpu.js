// All activations are f32. Consecutive fp16 weight pairs occupy a u32.
// Each dispatch is ordered with respect to earlier uses of pooled buffers.
export class GPU {
  constructor(device) {
    this.d = device;
    this.weights = new Map();
    this.pipelines = new Map();
    this.params = new Map();
    this.active = new Set();
    this.uploaded = new Set();
    this.pool = new Map();
    this.pooledBytes = 0;
    this.retired = [];
    this.binds = new WeakMap();
    this.id = 0;
    this.error = null;
    device.lost.then(info => { this.error = new Error('GPU 连接中断，请重新开始。' + info.message); });
    device.addEventListener('uncapturederror', e => {
      if (!this.error) {
        console.error(e.error.message);
        this.error = new Error('WebGPU 执行失败。' + e.error.message.slice(0, 230));
      }
    });
  }
  check() { if (this.error) throw this.error; }
  allocate(size, mappedAtCreation=false) {
    this.check();
    if (!Number.isSafeInteger(size) || size <= 0 || size > this.d.limits.maxStorageBufferBindingSize)
      throw Error('当前设备无法分配所需的 GPU 缓冲区。请缩短音频后重试。');
    return this.d.createBuffer({size, mappedAtCreation,
      usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  }
  buf(n) {
    const size=n*4;
    let b=this.pool.get(size)?.pop();
    if (b) this.pooledBytes-=size;
    else b=this.allocate(size);
    this.active.add(b);
    return b;
  }
  raw(data) {
    const b=this.allocate(Math.ceil(data.byteLength/4)*4,true);
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer,data.byteOffset,data.byteLength));
    b.unmap();
    return b;
  }
  upload(data) {
    const b=this.raw(data);
    this.uploaded.add(b);
    this.active.add(b);
    return b;
  }
  w(name) {
    if (typeof name!=='string') return name;
    const b=this.weights.get(name);
    if(!b) throw Error('缺少模型参数 '+name);
    return b;
  }
  free(...buffers) {
    for(const b of buffers) {
      if(!b || !this.active.delete(b)) continue;
      if(this.uploaded.delete(b) || b.size>32*1024*1024 || this.pooledBytes+b.size>160*1024*1024) {
        this.retired.push(b);
      } else {
        if(!this.pool.has(b.size)) this.pool.set(b.size,[]);
        this.pool.get(b.size).push(b);
        this.pooledBytes+=b.size;
      }
    }
  }
  flush() {
    if(this.encoder) {
      this.pass.end();
      this.d.queue.submit([this.encoder.finish()]);
      this.encoder=this.pass=null;
    }
    for(const b of this.retired) b.destroy();
    this.retired.length=0;
  }
  async sync() {
    this.flush();
    await this.d.queue.onSubmittedWorkDone();
    this.check();
  }
  clearTemp() {
    this.flush();
    for(const b of this.active) b.destroy();
    for(const list of this.pool.values()) for(const b of list) b.destroy();
    this.active.clear(); this.uploaded.clear(); this.pool.clear();
    this.pooledBytes=0;
    this.binds=new WeakMap();
    for(const b of this.params.values()) b.destroy();
    this.params.clear();
  }
  async read(buffer,n=buffer.size/4) {
    const size=n*4;
    this.flush();
    const target=this.d.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    try {
      const enc=this.d.createCommandEncoder();
      enc.copyBufferToBuffer(buffer,0,target,0,size);
      this.d.queue.submit([enc.finish()]);
      await target.mapAsync(GPUMapMode.READ);
      this.check();
      return new Float32Array(target.getMappedRange().slice(0));
    } finally { target.destroy(); }
  }
  run(key,code,buffers,x,y=1,z=1,params=[]) {
    this.check();
    let item=this.pipelines.get(key);
    if (!item || item.code!==code) {
      const module=this.d.createShaderModule({code,label:key});
      const pipeline=this.d.createComputePipeline({label:key,layout:'auto',compute:{module,entryPoint:'main'}});
      item={pipeline,code,layout:pipeline.getBindGroupLayout(0)};
      this.pipelines.set(key,item);
    }
    const resolved=buffers.map(b=>this.w(b));
    let dynamic=null;
    if(params.length) {
      const k=params.join(',');
      let param=this.params.get(k);
      if(!param) {
        param=this.raw(Uint32Array.from(params));
        if(this.params.size<384) this.params.set(k,param);
        else { this.retired.push(param); dynamic=param; }
      }
      resolved.push(param);
    }
    let node=this.binds;
    if(!dynamic) {
      for(const b of resolved) {
        let child=node.get(b);
        if(!child) {child=new WeakMap();node.set(b,child);}
        node=child;
      }
    }
    let group=dynamic?null:node.get(item);
    if(!group) {
      group=this.d.createBindGroup({layout:item.layout,entries:resolved.map((buffer,binding)=>({resource:{buffer},binding}))});
      if(!dynamic) node.set(item,group);
    }
    if(!this.encoder) {
      this.encoder=this.d.createCommandEncoder();
      this.pass=this.encoder.beginComputePass();
    }
    this.pass.setPipeline(item.pipeline);
    this.pass.setBindGroup(0,group);
    this.pass.dispatchWorkgroups(x,y,z);
  }
  linear(x,w,b,M,K,N,act='',residual=null) {
    if(K%4) throw Error('linear K='+K);
    const out=this.buf(M*N);
    const small=M<=16;
    const key=['mat',small?M:0,!!b,act,!!residual].join('-');
    const inputs=[x,w,out];
    if(b) inputs.push(b);
    if(residual) inputs.push(residual);
    this.run(key,this.pipelines.get(key)?.code ?? matrixShader(small?M:0,!!b,act,!!residual),
      inputs,Math.ceil(N/(small?16:32)),small?1:Math.ceil(M/32),1,[M,K,N]);
    return out;
  }
  norm(x,scale,bias,M,N,eps=1e-5) {
    const out=this.buf(M*N), key='norm'+!!scale+!!bias;
    this.run(key,this.pipelines.get(key)?.code ?? normShader(!!scale,!!bias),
      [x,out,...(scale?[scale]:[]),...(bias?[bias]:[])],M,1,1,[N,new Uint32Array(new Float32Array([eps]).buffer)[0]]);
    return out;
  }
  add(a,b,n) {
    const out=this.buf(n);
    this.run('add',`@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) i:vec3u){
 if(i.x<arrayLength(&c)){ c[i.x]=a[i.x]+b[i.x]; }}`,[a,b,out],Math.ceil(n/256));
    return out;
  }
}

function matrixShader(small,bias,activation,residual) {
  let index=3;
  return `
@group(0) @binding(0) var<storage,read> a:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec2u>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
${bias?'@group(0) @binding('+index+++') var<storage,read> b:array<f32>;':''}
${residual?'@group(0) @binding('+index+++') var<storage,read> r:array<f32>;':''}
@group(0) @binding(${index}) var<storage,read> p:array<u32>;
fn storeValue(i:u32,j:u32,v:f32) {
  if(i>=p[0] || j>=p[2]){return;}
  let idx=i*p[2]+j;
  var s=v${bias?'+b[j]':''};
  ${activation==='gelu'?`
  let z=abs(s)*0.70710678118;
  let t=1.0/(1.0+0.3275911*z);
  let er=1.0-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*exp(-z*z);
  s=0.5*s*(1.0+sign(s)*er);`:activation==='silu'?'s=s/(1.0+exp(-s));':''}
  y[idx]=s${residual?'+r[idx]':''};
}
fn weight(idx:u32)->vec4f {
 let u=w[idx];
 return vec4f(unpack2x16float(u.x),unpack2x16float(u.y));
}
`+(small?smallMat(small):largeMat);
}

function smallMat(m) {
  // The same four weights participate in every beam. Split the input width
  // over eight lanes, then reduce partial dot products in workgroup memory.
  const rows=Array.from({length:m},(_,i)=>i);
  return `
  var<workgroup> tmp:array<f32,${128*m}>;
  @compute @workgroup_size(8,16) fn main(@builtin(local_invocation_id) lid:vec3u,@builtin(workgroup_id) gid:vec3u) {
    let j=gid.x*16u+lid.y;
    let k=p[1]/4u;
    let lane=lid.y*8u+lid.x;
    ${rows.map(i=>'var sum'+i+'=0.0;').join('\n')}
    for(var t=lid.x;t<k;t+=8u){
      let q=weight(min(j,p[2]-1u)*k+t);
      ${rows.map(i=>'sum'+i+'+=dot(q,a['+i+'u*k+t]);').join('\n')}
    }
    ${rows.map(i=>'tmp[lane+'+(128*i)+'u]=sum'+i+';').join('\n')}
    workgroupBarrier();
    for(var row=lid.x;row<${m}u;row+=8u){
      let base=row*128u+lid.y*8u;
      let x0=(tmp[base]+tmp[base+1u])+(tmp[base+2u]+tmp[base+3u]);
      let x1=(tmp[base+4u]+tmp[base+5u])+(tmp[base+6u]+tmp[base+7u]);
      storeValue(row,j,x0+x1);
    }
  }`;
}
const largeMat=`
var<workgroup> ta:array<vec4f,128>;
var<workgroup> tw:array<vec4f,128>;
@compute @workgroup_size(8,8) fn main(@builtin(local_invocation_id) lid:vec3u,@builtin(workgroup_id) gid:vec3u) {
 let i0=gid.y*32u;
 let j0=gid.x*32u;
 let k=p[1]/4u;
 let tid=lid.y*8u+lid.x;
 var res:array<vec4f,4>;
 for(var t=0u;t<k;t+=4u) {
   for(var s=tid;s<128u;s+=64u) {
     let h=t+s%4u;
     ta[s]=select(vec4f(0),a[min(i0+s/4u,p[0]-1u)*k+min(h,k-1u)],h<k);
     tw[s]=select(vec4f(0),weight(min(j0+s/4u,p[2]-1u)*k+min(h,k-1u)),h<k);
   }
   workgroupBarrier();
   for(var u=0u;u<4u;u++){
     let c=lid.x*16u+u;
     let w0=tw[c];let w1=tw[c+4u];let w2=tw[c+8u];let w3=tw[c+12u];
     for(var i=0u;i<4u;i++){
       let v=ta[lid.y*16u+i*4u+u];
       res[i]+=vec4f(dot(v,w0),dot(v,w1),dot(v,w2),dot(v,w3));
     }
   }
   workgroupBarrier();
 }
 for(var i=0u;i<4u;i++){for(var j=0u;j<4u;j++){storeValue(i0+lid.y*4u+i,j0+lid.x*4u+j,res[i][j]);}}
}`;

function normShader(scale,bias) {
 let index=2;
 return `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
${scale?'@group(0) @binding('+index+++') var<storage,read> s:array<f32>;':''}
${bias?'@group(0) @binding('+index+++') var<storage,read> b:array<f32>;':''}
@group(0) @binding(${index}) var<storage,read> p:array<u32>;
var<workgroup> tmp:array<f32,128>;
fn reduce(i:u32, v:f32)->f32 {
 tmp[i]=v;
 workgroupBarrier();
 for(var k=64u;k>0u;k/=2u){
   if(i<k){tmp[i]+=tmp[i+k];}
   workgroupBarrier();
 }
 let result=tmp[0]; workgroupBarrier();return result;
}
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) i:u32) {
 let n=p[0];let row=gid.x*n;
 var mean=0.0;
 for(var h=i;h<n;h+=128u){mean+=x[row+h];}
 mean=reduce(i,mean)/f32(n);
 var variance=0.0;
 for(var h=i;h<n;h+=128u){let f=x[row+h]-mean;variance+=f*f;}
 let inv=inverseSqrt(reduce(i,variance)/f32(n)+bitcast<f32>(p[1]));
 for(var h=i;h<n;h+=128u){y[row+h]=(x[row+h]-mean)*inv${scale?'*s[h]':''}${bias?'+b[h]':''};}
}`;
}
