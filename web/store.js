// Night storage in IndexedDB (falls back to memory if unavailable, e.g. in
// some private-browsing modes). Only the compact night log is stored, never
// audio; results are recomputed from the log each time a night is opened, so
// algorithm updates apply to old nights too.

const DB = 'sleeping-maxing';
const NIGHTS = 'nights';
const KV = 'kv';

let dbp = null;
const mem = { nights: new Map(), kv: new Map() };

function open() {
  if (dbp) return dbp;
  dbp = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        db.createObjectStore(NIGHTS, { keyPath: 'id' });
        db.createObjectStore(KV);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbp;
}

async function tx(store, mode, fn) {
  const db = await open();
  if (!db) return fn(null);
  return new Promise((resolve, reject) => {
    const t = db.transaction(store, mode);
    const s = t.objectStore(store);
    let result;
    Promise.resolve(fn(s)).then((r) => { result = r; });
    t.oncomplete = () => resolve(result);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error);
  });
}

const req = (r) => new Promise((resolve, reject) => {
  r.onsuccess = () => resolve(r.result);
  r.onerror = () => reject(r.error);
});

export async function saveNight(night) {
  return tx(NIGHTS, 'readwrite', (s) => (s ? req(s.put(night)) : mem.nights.set(night.id, night)));
}

export async function getNight(id) {
  return tx(NIGHTS, 'readonly', (s) => (s ? req(s.get(id)) : mem.nights.get(id)));
}

export async function deleteNight(id) {
  return tx(NIGHTS, 'readwrite', (s) => (s ? req(s.delete(id)) : mem.nights.delete(id)));
}

/** Summaries only, newest first. */
export async function listNights() {
  const all = await tx(NIGHTS, 'readonly', (s) => (s ? req(s.getAll()) : [...mem.nights.values()]));
  return (all || [])
    .map(({ id, summary }) => ({ id, ...summary }))
    .sort((a, b) => b.start - a.start);
}

export async function kvGet(key) {
  return tx(KV, 'readonly', (s) => (s ? req(s.get(key)) : mem.kv.get(key)));
}

export async function kvSet(key, value) {
  return tx(KV, 'readwrite', (s) => (s ? req(s.put(value, key)) : mem.kv.set(key, value)));
}

export async function kvDelete(key) {
  return tx(KV, 'readwrite', (s) => (s ? req(s.delete(key)) : mem.kv.delete(key)));
}

// Small synchronous settings in localStorage (guarded: it can throw).
export function getSetting(key, fallback) {
  try {
    const v = localStorage.getItem(`sm.${key}`);
    return v === null ? fallback : JSON.parse(v);
  } catch {
    return fallback;
  }
}

export function setSetting(key, value) {
  try {
    localStorage.setItem(`sm.${key}`, JSON.stringify(value));
  } catch {
    /* storage unavailable: setting just won't persist */
  }
}
