import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useState } from 'react';
import { api, errorMessage } from '../../api/client';
import { qk } from '../../api/queries';
import { toast } from '../../stores';

export interface UploadState {
  total: number;
  done: number;
  ok: number;
  failures: { filename: string; message: string }[];
  running: boolean;
}

const CHUNK = 4;

/** 複数ファイルを少数ずつ送る。ファイル数ベースの進捗と、ファイルごとの失敗を保持する。 */
export function useUpload(onAdded: () => void) {
  const qc = useQueryClient();
  const [state, setState] = useState<UploadState | null>(null);

  const upload = useCallback(
    async (all: File[]) => {
      const files = all.filter((f) => f.type.startsWith('image/') || /\.(png|jpe?g|gif|webp|bmp|tiff?)$/i.test(f.name));
      const rejected = all.filter((f) => !files.includes(f)).map((f) => ({ filename: f.name, message: '画像ファイルではない' }));
      if (files.length === 0 && rejected.length === 0) return;
      let s: UploadState = { total: all.length, done: rejected.length, ok: 0, failures: rejected, running: true };
      setState(s);
      for (let i = 0; i < files.length; i += CHUNK) {
        const chunk = files.slice(i, i + CHUNK);
        try {
          const { results } = await api.upload(chunk);
          s = {
            ...s,
            done: s.done + chunk.length,
            ok: s.ok + results.filter((r) => r.ok).length,
            failures: [...s.failures, ...results.filter((r) => !r.ok).map((r) => ({ filename: r.filename, message: r.message ?? r.code ?? '失敗' }))],
          };
        } catch (e) {
          s = { ...s, done: s.done + chunk.length, failures: [...s.failures, ...chunk.map((f) => ({ filename: f.name, message: errorMessage(e) }))] };
        }
        setState(s);
      }
      s = { ...s, running: false };
      setState(s);
      await qc.refetchQueries({ queryKey: qk.inbox, type: 'active' });
      void qc.invalidateQueries({ queryKey: qk.trainSummary });
      if (s.ok > 0) {
        toast.success(`${s.ok} 件をアップロードした（未分類）`);
        onAdded();
      }
      if (s.failures.length) toast.error(`${s.failures.length} 件のアップロードに失敗した`);
    },
    [qc, onAdded],
  );

  return { state, upload, dismiss: () => setState(null) };
}
