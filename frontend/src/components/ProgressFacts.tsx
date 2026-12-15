import type { Job } from '../api/types';
import { progressFacts } from './jobProgress';

/** 進捗バーの下の内訳（件数・バイト数・速度・残り時間）。学習と分類で共用する。 */
export function ProgressFacts({ progress }: { progress: Job['progress'] }) {
  const facts = progressFacts(progress);
  if (facts.length === 0) return null;
  return (
    <ul className="flex flex-wrap gap-x-3 gap-y-0.5 text-xs text-muted tnum" aria-label="進捗の内訳">
      {facts.map((f) => <li key={f}>{f}</li>)}
    </ul>
  );
}
