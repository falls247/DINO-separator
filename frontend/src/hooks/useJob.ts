import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import { qk } from '../api/queries';
import { isTerminal, type Job } from '../api/types';

/**
 * ジョブの進捗を取得する。SSE（イベント名 "job"）を購読し、切断・非対応のときは
 * GET /api/jobs/{id} のポーリングへ切り替える。終端状態で購読を閉じる（閉じないと EventSource が再接続し続ける）。
 */
export function useJob(jobId: string | null, onDone?: (job: Job) => void): { job: Job | null; via: 'sse' | 'poll' | null } {
  const [state, setState] = useState<{ id: string | null; job: Job | null; via: 'sse' | 'poll' | null }>({ id: null, job: null, via: null });
  const qc = useQueryClient();
  const doneRef = useRef(onDone);
  useEffect(() => {
    doneRef.current = onDone;
  });

  useEffect(() => {
    if (!jobId) return;
    let closed = false;
    let es: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let finished = false;

    const update = (job: Job, via: 'sse' | 'poll') => {
      if (closed) return;
      setState({ id: jobId, job, via });
      if (isTerminal(job) && !finished) {
        finished = true;
        es?.close();
        doneRef.current?.(job);
        // 画面で終了を見たので表示済みにする（次の起動時に同じ完了トーストを出さない）
        if (job.kind === 'train' || job.kind === 'classify') {
          const kind = job.kind;
          void api.markJobSeen(job.id).catch(() => undefined).finally(() => void qc.invalidateQueries({ queryKey: qk.latestJob(kind) }));
        }
      }
    };

    const poll = () => {
      if (closed || finished) return;
      api
        .getJob(jobId)
        .then((j) => update(j, 'poll'))
        .catch(() => undefined)
        .finally(() => {
          if (!closed && !finished) timer = setTimeout(poll, 1000);
        });
    };

    if (typeof EventSource === 'undefined') {
      poll();
    } else {
      es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
      es.addEventListener('job', (ev) => {
        try {
          update(JSON.parse((ev as MessageEvent<string>).data) as Job, 'sse');
        } catch {
          /* 不正なイベントは無視 */
        }
      });
      es.onerror = () => {
        if (finished) return;
        es?.close();
        es = null;
        poll();
      };
    }
    return () => {
      closed = true;
      es?.close();
      if (timer) clearTimeout(timer);
    };
  }, [jobId, qc]);

  return state.id === jobId ? { job: state.job, via: state.via } : { job: null, via: null };
}
