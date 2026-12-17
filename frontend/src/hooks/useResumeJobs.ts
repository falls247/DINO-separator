import { useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';
import { api } from '../api/client';
import { qk } from '../api/queries';
import { jobSummary } from '../components/LastJobResult';
import { isCancelled } from '../components/CancelJobButton';
import { toast, useUi } from '../stores';

const KINDS = ['train', 'classify'] as const;

/**
 * 起動時（画面の再読み込み・別タブ）に、実行中のジョブの ID を取り直す。
 * ジョブ ID はメモリ（Zustand）にしか持たないため、これがないと再読み込みで進捗へ戻れない。
 * あわせて、まだ表示していない終了ジョブ（再読み込みのあいだに終わった結果）の完了トーストを1回だけ出す。
 * 表示済みの判定はサーバー側（POST /api/jobs/{id}/seen）に持つ。
 */
export function useResumeJobs(): void {
  const qc = useQueryClient();
  useEffect(() => {
    let cancelled = false;
    api
      .listActiveJobs()
      .then((jobs) => {
        if (cancelled) return;
        const { jobs: cur, setJob } = useUi.getState();
        for (const j of jobs) {
          if ((j.kind === 'train' || j.kind === 'classify') && !cur[j.kind]) setJob(j.kind, j.id);
        }
      })
      .catch(() => undefined); // 取れなくても通常の操作は続けられる
    for (const kind of KINDS) {
      api
        .getLatestJob(kind)
        .then((job) => {
          if (cancelled || !job || job.seen) return;
          const text = `${kind === 'train' ? '学習' : '分類'}が終わっていた。${jobSummary(job)}`;
          if (job.state === 'succeeded') toast.success(text);
          else if (isCancelled(job)) toast.info(text);
          else toast.error(text);
          void api.markJobSeen(job.id).finally(() => void qc.invalidateQueries({ queryKey: qk.latestJob(kind) }));
        })
        .catch(() => undefined);
    }
    return () => {
      cancelled = true;
    };
  }, [qc]);
}
