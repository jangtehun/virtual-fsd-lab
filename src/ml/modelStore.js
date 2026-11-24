// 모델 버전 관리: 각 버전을 별도 키(indexeddb://vfsd-{kind}-v{n})로 저장 → 이전 버전 복원 가능
import * as tf from '@tensorflow/tfjs';
import { db } from '../storage/db.js';

const key = (kind, v) => `indexeddb://vfsd-${kind}-v${v}`;

export async function listVersions(kind) {
  return (await db.get('kv', `versions:${kind}`)) || [];
}

export async function saveModelVersion(kind, model, info) {
  const versions = await listVersions(kind);
  const v = versions.length ? Math.max(...versions.map((x) => x.version)) + 1 : 1;
  const res = await model.save(key(kind, v));
  const entry = { version: v, createdAt: Date.now(), bytes: res.modelArtifactsInfo ? res.modelArtifactsInfo.weightDataBytes : 0, ...info };
  versions.push(entry);
  await db.put('kv', `versions:${kind}`, versions);
  return entry;
}

export async function loadModelVersion(kind, v) {
  return tf.loadLayersModel(key(kind, v));
}

export async function deleteModelVersion(kind, v) {
  try { await tf.io.removeModel(key(kind, v)); } catch { /* 이미 없음 */ }
  const versions = (await listVersions(kind)).filter((x) => x.version !== v);
  await db.put('kv', `versions:${kind}`, versions);
}

export async function updateVersionInfo(kind, v, patch) {
  const versions = await listVersions(kind);
  const e = versions.find((x) => x.version === v);
  if (e) Object.assign(e, patch);
  await db.put('kv', `versions:${kind}`, versions);
}
