import type {
  BaseHumanClip,
  BaseSceneType,
  BodyBuild,
  BodyGender,
  PersonaTraitProfile,
  SkinToneClass,
} from '../types/studio';

const DB_NAME = 'personalab_base_videos_v1';
const META_STORE = 'meta';
const BLOB_STORE = 'blobs';

function openBaseVideoDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(META_STORE)) {
        db.createObjectStore(META_STORE, { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains(BLOB_STORE)) {
        db.createObjectStore(BLOB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function listBaseClips(): Promise<BaseHumanClip[]> {
  try {
    const db = await openBaseVideoDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readonly');
      const req = tx.objectStore(META_STORE).getAll();
      req.onsuccess = () => {
        const items = (req.result as BaseHumanClip[]) ?? [];
        items.sort((a, b) => b.createdAt - a.createdAt);
        resolve(items);
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

export async function saveBaseClip(clip: BaseHumanClip, blob: Blob): Promise<void> {
  const db = await openBaseVideoDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction([META_STORE, BLOB_STORE], 'readwrite');
    tx.objectStore(META_STORE).put(clip);
    tx.objectStore(BLOB_STORE).put(blob, clip.id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function getBaseClipUrl(id: string): Promise<string | null> {
  const db = await openBaseVideoDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(BLOB_STORE, 'readonly');
    const req = tx.objectStore(BLOB_STORE).get(id);
    req.onsuccess = () => {
      const blob = req.result as Blob | undefined;
      resolve(blob ? URL.createObjectURL(blob) : null);
    };
    req.onerror = () => reject(req.error);
  });
}

export async function deleteBaseClip(id: string): Promise<void> {
  const db = await openBaseVideoDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction([META_STORE, BLOB_STORE], 'readwrite');
    tx.objectStore(META_STORE).delete(id);
    tx.objectStore(BLOB_STORE).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export function probeVideoDuration(blob: Blob): Promise<number> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const vid = document.createElement('video');
    vid.preload = 'metadata';
    const cleanup = () => URL.revokeObjectURL(url);
    vid.onloadedmetadata = () => {
      const dur = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 6;
      cleanup();
      resolve(Math.round(dur));
    };
    vid.onerror = () => {
      cleanup();
      resolve(6);
    };
    vid.src = url;
  });
}

const BUILD_ORDER: BodyBuild[] = ['slim', 'fit', 'athletic', 'large'];
const SKIN_ORDER: SkinToneClass[] = ['fair', 'light', 'medium', 'tan', 'deep'];

export function scoreBaseClipMatch(
  traits: PersonaTraitProfile,
  clip: BaseHumanClip
): number {
  let score = 0;

  if (clip.bodyBuild === traits.bodyBuild) {
    score += 55;
  } else {
    const idxA = BUILD_ORDER.indexOf(traits.bodyBuild);
    const idxB = BUILD_ORDER.indexOf(clip.bodyBuild);
    if (Math.abs(idxA - idxB) === 1) {
      score += 20;
    }
  }

  if (clip.gender === traits.gender) {
    score += 40;
  } else if (clip.gender === 'neutral' || traits.gender === 'neutral') {
    score += 18;
  }

  const skinDist = Math.abs(
    SKIN_ORDER.indexOf(traits.skinTone) - SKIN_ORDER.indexOf(clip.skinTone)
  );
  if (skinDist === 0) score += 20;
  else if (skinDist === 1) score += 10;

  if (clip.scene === traits.idealScene) {
    score += 15;
  }

  return score;
}

export function findBestBaseClip(
  traits: PersonaTraitProfile,
  clips: BaseHumanClip[]
): { clip: BaseHumanClip; score: number } | null {
  if (clips.length === 0) return null;
  let best: BaseHumanClip | null = null;
  let bestScore = -1;

  for (const clip of clips) {
    const s = scoreBaseClipMatch(traits, clip);
    if (s > bestScore) {
      bestScore = s;
      best = clip;
    }
  }

  return best ? { clip: best, score: bestScore } : null;
}

export function formatBuildLabel(build: BodyBuild): string {
  switch (build) {
    case 'slim':
      return 'Slim';
    case 'fit':
      return 'Fit';
    case 'athletic':
      return 'Athletic';
    case 'large':
      return 'Large';
  }
}

export function formatGenderLabel(gender: BodyGender): string {
  switch (gender) {
    case 'female':
      return 'Female';
    case 'male':
      return 'Male';
    case 'neutral':
      return 'Neutral';
  }
}

export function formatSceneLabel(scene: BaseSceneType): string {
  switch (scene) {
    case 'streamer-desk':
      return 'Streamer Desk';
    case 'video-call':
      return 'Video Call';
    case 'standing-creator':
      return 'Standing Creator';
  }
}
