import { DEFAULT_GUIDELINES, GuidelinesData, RoadImageRecord } from '../types';

const DB_NAME = 'RoadLabelADAS_DB';
const DB_VERSION = 1;
const STORE_IMAGES = 'images';
const STORE_SETTINGS = 'settings';
const GUIDELINES_KEY = 'guidelines';

let dbPromise: Promise<IDBDatabase> | null = null;

function openDB(): Promise<IDBDatabase> {
  if (dbPromise) return dbPromise;

  dbPromise = new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_IMAGES)) {
        db.createObjectStore(STORE_IMAGES, { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains(STORE_SETTINGS)) {
        db.createObjectStore(STORE_SETTINGS, { keyPath: 'key' });
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => {
      dbPromise = null;
      reject(request.error ?? new Error('Failed to open IndexedDB.'));
    };
  });

  return dbPromise;
}

export async function getAllImages(): Promise<RoadImageRecord[]> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_IMAGES, 'readonly');
    const store = tx.objectStore(STORE_IMAGES);
    const req = store.getAll();
    req.onsuccess = () => {
      const records = (req.result as RoadImageRecord[]) ?? [];
      records.sort((a, b) => a.createdAt - b.createdAt);
      resolve(records);
    };
    req.onerror = () => reject(req.error ?? new Error('Failed to load images from IndexedDB.'));
  });
}

export async function saveImage(record: RoadImageRecord): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_IMAGES, 'readwrite');
    tx.objectStore(STORE_IMAGES).put(record);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save image to IndexedDB.'));
  });
}

export async function saveImagesBatch(records: RoadImageRecord[]): Promise<void> {
  if (!records.length) return;
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_IMAGES, 'readwrite');
    const store = tx.objectStore(STORE_IMAGES);
    for (const rec of records) {
      store.put(rec);
    }
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save images batch to IndexedDB.'));
  });
}

export async function deleteImageRecord(id: string): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_IMAGES, 'readwrite');
    tx.objectStore(STORE_IMAGES).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete image from IndexedDB.'));
  });
}

export async function getGuidelines(): Promise<GuidelinesData> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_SETTINGS, 'readonly');
    const req = tx.objectStore(STORE_SETTINGS).get(GUIDELINES_KEY);
    req.onsuccess = () => {
      const entry = req.result as { key: string; value: GuidelinesData } | undefined;
      resolve(entry?.value ? { ...DEFAULT_GUIDELINES, ...entry.value } : { ...DEFAULT_GUIDELINES });
    };
    req.onerror = () => reject(req.error ?? new Error('Failed to load guidelines.'));
  });
}

export async function saveGuidelines(guidelines: GuidelinesData): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_SETTINGS, 'readwrite');
    tx.objectStore(STORE_SETTINGS).put({
      key: GUIDELINES_KEY,
      value: { ...guidelines, updatedAt: Date.now() },
    });
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save guidelines.'));
  });
}

const SEED_KEY = 'starter_scenes_seeded_v1';

export async function getInitialSeedDone(): Promise<boolean> {
  const db = await openDB();
  return new Promise((resolve) => {
    const tx = db.transaction(STORE_SETTINGS, 'readonly');
    const req = tx.objectStore(STORE_SETTINGS).get(SEED_KEY);
    req.onsuccess = () => resolve(Boolean(req.result?.value));
    req.onerror = () => resolve(false);
  });
}

export async function markInitialSeedDone(): Promise<void> {
  const db = await openDB();
  return new Promise((resolve) => {
    const tx = db.transaction(STORE_SETTINGS, 'readwrite');
    tx.objectStore(STORE_SETTINGS).put({ key: SEED_KEY, value: true });
    tx.oncomplete = () => resolve();
    tx.onerror = () => resolve();
  });
}
