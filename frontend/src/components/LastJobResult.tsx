import type { Job } from '../api/types';
import { isCancelled } from './CancelJobButton';

type Failure = { path: string; reason: string };
type Result = { model_version?: number; n_images?: number; n_classified?: number; n_failed?: number; failures?: Failure[] };

const KIND_LABEL = { train: '学習', classify: '分類' } as const;
const when = (iso: string | null | undefined) => (iso ? new Date(iso).toLocaleString('ja-JP', { dateStyle: 'short', timeStyle: 'medium' }) : '時刻不明');

/** 終わったジョブの一行説明（完了トーストと結果欄で共通）。activeVersion は現在使用中の版（学習の結果欄で、後から版を切り替えたときの表示に使う）。 */
export function jobSummary(job: Job, activeVersion?: number): string {
  const r = (job.result ?? {}) as Result;
  const label = KIND_LABEL[job.kind as keyof typeof KIND_LABEL] ?? job.kind;
  if (job.state === 'succeeded') {
    const counts = `（画像 ${r.n_images?.toLocaleString()} 枚、読み込み失敗 ${r.n_failed ?? 0} 件）`;
    const switched = activeVersion !== undefined && activeVersion !== r.model_version;
    return job.kind === 'train'
      ? switched
        ? `完了：版 ${r.model_version} を作成した${counts}。現在は版 ${activeVersion} を使用中`
        : `完了：版 ${r.model_version} を使用中にした${counts}`
      : `${label}の結果：${r.n_classified ?? 0} 件を処理（読み込み失敗 ${r.n_failed ?? 0} 件）`;
  }
  if (isCancelled(job)) return `中止した。${job.kind === 'train' ? '計算済みのハッシュと特徴は残っているので、次の学習は続きから計算する' : '済んだ項目の分類結果は残る'}`;
  const msg = job.error?.message ?? '不明なエラー';
  return job.error?.message === 'interrupted by server restart' ? `${label}はサーバーの再起動で中断された` : `失敗：${msg}`;
}

/** 終わったジョブの結果（終了時刻、成功／失敗／中止、失敗した画像の一覧）。再読み込み後も直近のものを出す。 */
export function LastJobResult({ job, activeVersion, onDismiss }: { job: Job; activeVersion?: number; onDismiss?: () => void }) {
  const r = (job.result ?? {}) as Result;
  const failures = r.failures ?? [];
  const nFailed = r.n_failed ?? failures.length;
  const tone = job.state === 'succeeded' ? 'border-ok bg-ok-soft text-ok' : isCancelled(job) ? 'border-border bg-surface2 text-muted' : 'border-danger bg-danger-soft text-danger';
  return (
    <div className={`mt-3 rounded-md border px-3 py-2 ${tone}`} role="status" data-testid={`last-job-${job.kind}`}>
      <div className="flex items-start gap-2">
        <span className="flex-1">{jobSummary(job, activeVersion)}</span>
        {onDismiss && (
          <button type="button" aria-label="結果を閉じる" className="text-muted hover:text-fg" onClick={onDismiss}>
            ✕
          </button>
        )}
      </div>
      <div className="text-[11px] opacity-80 tnum">終了：{when(job.finished_at)}</div>
      {nFailed > 0 && (
        <details className="mt-1 text-xs">
          <summary className="cursor-pointer">読み込みに失敗した画像（{nFailed} 件{failures.length < nFailed ? `、${failures.length} 件を表示` : ''}）</summary>
          <ul className="mt-1 max-h-40 list-disc overflow-auto pl-5">
            {failures.map((f, i) => (
              <li key={i}>
                {f.path}：{f.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
