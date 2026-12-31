// Fetch and decode one DECIMA record (see pack.py for the layout).

export async function loadMeta(base) {
  const r = await fetch(`${base}/meta.json`);
  if (!r.ok) throw new Error(`meta.json: ${r.status}`);
  return r.json();
}

export async function fetchRecord(base, meta, row) {
  const R = meta.record_bytes, s = row * R, e = s + R - 1;
  const r = await fetch(`${base}/${meta.records}`, { headers: { Range: `bytes=${s}-${e}` } });
  if (r.status !== 206) throw new Error(`Range request not honoured (HTTP ${r.status})`);
  const buf = await r.arrayBuffer();
  if (buf.byteLength !== R) throw new Error(`short record: ${buf.byteLength} of ${R} bytes`);
  return decodeRecord(buf, meta);
}

export function decodeRecord(buf, meta) {
  const dv = new DataView(buf);
  const NQ = meta.stored.length, NI = meta.info.length, K = meta.n_keep, bits = meta.bits;
  const sid = dv.getBigInt64(0, true);
  const lo = [], hi = [];
  for (let k = 0; k < NQ; k++) { lo.push(dv.getFloat32(8 + 4 * k, true)); hi.push(dv.getFloat32(8 + 4 * (NQ + k), true)); }
  const info = {};
  for (let i = 0; i < NI; i++) info[meta.info[i]] = dv.getFloat32(8 + 8 * NQ + 4 * i, true);
  const codes = new Uint8Array(buf, meta.header_bytes, NQ * K * bits / 8);
  const L = (1 << bits) - 1;
  const samples = {};
  for (let k = 0; k < NQ; k++) {
    const out = new Float32Array(K), step = (hi[k] - lo[k]) / L;
    for (let j = 0; j < K; j++) {
      let q;
      if (bits === 8) q = codes[k * K + j];
      else { const b = codes[(k * K + j) >> 1]; q = (j & 1) ? (b >> 4) : (b & 15); }
      out[j] = lo[k] + q * step;
    }
    samples[meta.stored[k]] = out;
  }
  return { sid, lo, hi, info, samples };
}
