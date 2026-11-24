// IndexedDB 래퍼 (학습 데이터 청크, 연구소 상태, 기록). 모델 가중치는 tf.io 'indexeddb://' 사용
const DB_NAME = 'vfsd-lab';
const STORES = ['kv', 'ai-data', 'npc-data'];
let dbp = null;

function open() {
  if (dbp) return dbp;
  dbp = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      for (const s of STORES) if (!req.result.objectStoreNames.contains(s)) req.result.createObjectStore(s);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbp;
}

function tx(store, mode, fn) {
  return open().then((db) => new Promise((resolve, reject) => {
    const t = db.transaction(store, mode);
    const st = t.objectStore(store);
    let result;
    Promise.resolve(fn(st)).then((r) => { result = r; });
    t.oncomplete = () => resolve(result instanceof IDBRequest ? result.result : result);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error || new Error('transaction aborted'));
  }));
}

export const db = {
  get: (store, key) => tx(store, 'readonly', (st) => st.get(key)),
  put: (store, key, value) => tx(store, 'readwrite', (st) => { st.put(value, key); }),
  del: (store, key) => tx(store, 'readwrite', (st) => { st.delete(key); }),
  clear: (store) => tx(store, 'readwrite', (st) => { st.clear(); }),
  keys: (store) => tx(store, 'readonly', (st) => st.getAllKeys()),
};

export async function storageEstimate() {
  if (navigator.storage && navigator.storage.estimate) {
    const e = await navigator.storage.estimate();
    return { usage: e.usage || 0, quota: e.quota || 0 };
  }
  return { usage: 0, quota: 0 };
}

export async function requestPersistence() {
  try { if (navigator.storage && navigator.storage.persist) return await navigator.storage.persist(); } catch { /* 무시 */ }
  return false;
}
