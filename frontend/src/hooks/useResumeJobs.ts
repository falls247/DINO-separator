import { useEffect } from 'react';
import { api } from '../api/client';
import { useUi } from '../stores';

/**
 * 起動時（画面の再読み込み・別タブ）に、実行中のジョブの ID を取り直す。
 * ジョブ ID はメモリ（Zustand）にしか持たないため、これがないと再読み込みで進捗へ戻れない。
 */
export function useResumeJobs(): void {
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
    return () => {
      cancelled = true;
    };
  }, []);
}
