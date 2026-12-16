import { useMutation } from '@tanstack/react-query';
import { api, errorMessage } from '../api/client';
import type { Job } from '../api/types';
import { toast } from '../stores';
import { Button } from './ui';

/** 実行中・待機中のジョブを中止する。実行中は次の区切り（進捗の報告）で止まるので、それまで「中止中…」と出す。 */
export function CancelJobButton({ job }: { job: Job }) {
  const cancel = useMutation({
    mutationFn: () => api.cancelJob(job.id),
    onError: (e) => toast.error(`中止できなかった：${errorMessage(e)}`),
  });
  const waiting = job.cancel_requested || cancel.isPending;
  return (
    <Button disabled={waiting} onClick={() => cancel.mutate()}>
      {waiting ? '中止中…' : '中止'}
    </Button>
  );
}

/** 中止で終わったジョブか。 */
export const isCancelled = (job: Job) => job.state === 'failed' && job.error?.code === 'JOB_CANCELLED';
