// Fixed revisions keep the browser model and the bundled tensor layout in sync.
const base = 'https://huggingface.co/AudioCC-Lab/SLM-SS/resolve/fe207918632f14a40040c4719a567bc45f921b9a/webgpu/';
const hex = buf => Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('');
const valid = async (data, entry) =>
  data.byteLength === entry.bytes && hex(await crypto.subtle.digest('SHA-256', data)) === entry.sha256;

export async function readShard(entry, signal) {
  signal.throwIfAborted();
  const url = base + entry.name + '.bin';
  let cache;
  try {
    cache = await caches.open('slm-ss-webgpu-v1');
    const hit = await cache.match(url);
    if (hit) {
      const data = new Uint8Array(await hit.arrayBuffer());
      if (await valid(data,entry)) return data;
      await cache.delete(url);
    }
  } catch { /* The cache is optional, e.g. in a private window. */ }

  for (let attempt = 0; attempt < 3; attempt++) {
    signal.throwIfAborted();
    try {
      const response = await fetch(url, {
        mode:'cors', credentials:'omit', referrerPolicy:'no-referrer',
        cache:attempt ? 'reload' : 'default',
        signal:AbortSignal.any([signal, AbortSignal.timeout(240000)])
      });
      if (!response.ok) throw Error('HTTP ' + response.status);
      const bytes = new Uint8Array(await response.arrayBuffer());
      if (!await valid(bytes,entry)) throw Error('SHA-256 校验失败');
      try { await cache?.put(url,new Response(bytes)); } catch { /* Out of storage */ }
      return bytes;
    } catch (error) {
      signal.throwIfAborted();
      if (attempt === 2) {
        throw Error('无法从 Hugging Face 下载模型。请检查网络后重试，已缓存的分片可继续使用。' + error.message);
      }
      await new Promise(resolve => setTimeout(resolve,1000*(attempt+1)));
    }
  }
}
