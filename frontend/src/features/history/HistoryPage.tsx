import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { api, errorMessage } from '../../api/client';
import { qk } from '../../api/queries';
import { Badge, Button, Card, ErrorNote, PageHeader } from '../../components/ui';
import { toast } from '../../stores';

const PAGE_SIZE = 50;

export function HistoryPage() {
  const qc = useQueryClient();
  const [page, setPage] = useState(1);
  const ops = useQuery({ queryKey: [...qk.operations, page], queryFn: () => api.listOperations(page, PAGE_SIZE), staleTime: 0, refetchOnMount: 'always' });
  const [reasons, setReasons] = useState<Record<string, string>>({});

  const undo = useMutation({
    mutationFn: (id: string) => api.undo(id),
    onSuccess: (r, id) => {
      setReasons((s) => {
        const { [id]: _drop, ...rest } = s;
        return rest;
      });
      toast.success(`取り消した：${r.restored_filename} を受信箱へ戻した`);
      void qc.invalidateQueries({ queryKey: qk.operations });
      void qc.invalidateQueries({ queryKey: qk.inbox });
      void qc.invalidateQueries({ queryKey: qk.tree });
      void qc.invalidateQueries({ queryKey: qk.trainSummary });
    },
    onError: (e, id) => {
      setReasons((s) => ({ ...s, [id]: errorMessage(e) }));
      void qc.invalidateQueries({ queryKey: qk.operations });
    },
  });

  const total = ops.data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  return (
    <div className="h-full overflow-auto p-5">
      <PageHeader title="履歴" sub="保存（移動）の履歴。取り消すと元の受信箱へ戻る。" />
      {ops.error && <ErrorNote error={ops.error} onRetry={() => void ops.refetch()} />}
      <Card>
        <table className="w-full tnum">
          <thead>
            <tr className="border-b border-border text-left text-xs text-muted">
              <th className="py-1.5 pr-3 font-medium">日時</th>
              <th className="py-1.5 pr-3 font-medium">ファイル名</th>
              <th className="py-1.5 pr-3 font-medium">移動元</th>
              <th className="py-1.5 pr-3 font-medium">移動先</th>
              <th className="py-1.5 text-right font-medium">操作</th>
            </tr>
          </thead>
          <tbody>
            {ops.data?.items.map((o) => (
              <tr key={o.id} className="border-b border-border align-top last:border-0">
                <td className="py-2 pr-3 whitespace-nowrap text-muted">{new Date(o.created_at).toLocaleString('ja-JP', { dateStyle: 'short', timeStyle: 'medium' })}</td>
                <td className="py-2 pr-3 font-medium break-all">{o.filename}</td>
                <td className="py-2 pr-3 text-muted">受信箱（temp）/ {o.src_filename}</td>
                <td className="py-2 pr-3 break-all">
                  {o.dest_area === 'unknown' ? <Badge tone="accent">該当なし保存先</Badge> : <Badge>ライブラリ</Badge>} <span className="font-mono text-xs">{o.dest_path}</span>
                </td>
                <td className="py-2 text-right">
                  {o.undone ? (
                    <Badge tone="neutral">取り消し済み</Badge>
                  ) : (
                    <div className="flex flex-col items-end gap-1">
                      <Button className="!px-2 !py-0.5 text-xs" disabled={undo.isPending} onClick={() => undo.mutate(o.id)}>
                        取り消す
                      </Button>
                      {reasons[o.id] && (
                        <span role="alert" className="max-w-64 text-xs text-danger">
                          取り消せない：{reasons[o.id]}
                        </span>
                      )}
                    </div>
                  )}
                </td>
              </tr>
            ))}
            {ops.data && ops.data.items.length === 0 && (
              <tr>
                <td colSpan={5} className="py-6 text-center text-muted">
                  履歴はまだない
                </td>
              </tr>
            )}
          </tbody>
        </table>
        {pages > 1 && (
          <div className="mt-3 flex items-center justify-end gap-2">
            <Button disabled={page <= 1} onClick={() => setPage(page - 1)}>前へ</Button>
            <span className="tnum text-muted">{page} / {pages}</span>
            <Button disabled={page >= pages} onClick={() => setPage(page + 1)}>次へ</Button>
          </div>
        )}
      </Card>
    </div>
  );
}
