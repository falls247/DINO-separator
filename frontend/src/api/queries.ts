import { keepPreviousData, useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { api, patchSettings } from './client';
import type { InboxQuery, SettingsBody } from './types';

export const qk = {
  settings: ['settings'] as const,
  tree: ['tree'] as const,
  trainSummary: ['train-summary'] as const,
  trainHeads: ['train-heads'] as const,
  models: ['models'] as const,
  model: (v: number) => ['models', v] as const,
  inbox: ['inbox'] as const,
  inboxList: (q: InboxQuery) => ['inbox', 'list', q] as const,
  operations: ['operations'] as const,
  latestJob: (kind: 'train' | 'classify') => ['jobs', 'latest', kind] as const,
};

// config.toml は手で編集され得るため、画面を開くたびに取得し直す。
export const useSettings = () => useQuery({ queryKey: qk.settings, queryFn: api.getSettings, staleTime: 0, refetchOnMount: 'always' });
export const useTree = () => useQuery({ queryKey: qk.tree, queryFn: api.getTree, staleTime: 0, refetchOnMount: 'always' });
export const useTrainSummary = () => useQuery({ queryKey: qk.trainSummary, queryFn: api.getTrainSummary, staleTime: 0, refetchOnMount: 'always' });
// 学習方法ごとの、学習を始められるか。設定（学習方法・タイル）を保存したら取り直す
export const useTrainHeads = () => useQuery({ queryKey: qk.trainHeads, queryFn: api.getTrainHeads, staleTime: 0, refetchOnMount: 'always' });
export const useModels = () => useQuery({ queryKey: qk.models, queryFn: api.listModels, staleTime: 0, refetchOnMount: 'always' });
export const useModel = (version: number | null) =>
  useQuery({ queryKey: qk.model(version ?? -1), queryFn: () => api.getModel(version as number), enabled: version !== null, placeholderData: keepPreviousData });

export const useCvResults = (version: number, truth: string | null, predicted: string | null) =>
  useInfiniteQuery({
    queryKey: ['models', version, 'cv-results', truth, predicted] as const,
    initialPageParam: 1,
    queryFn: ({ pageParam }) => api.getCvResults(version, { truth: truth as string, predicted: predicted as string, page: pageParam }),
    getNextPageParam: (last) => (last.page * last.page_size < last.total ? last.page + 1 : undefined),
    enabled: truth !== null && predicted !== null,
  });

/** kind ごとの直近の終了ジョブ。再読み込みのあいだに終わった結果を出すために使う。 */
export const useLatestJob = (kind: 'train' | 'classify') =>
  useQuery({ queryKey: qk.latestJob(kind), queryFn: () => api.getLatestJob(kind), staleTime: 0, refetchOnMount: 'always' });

export function useInboxList(q: Omit<InboxQuery, 'page'>, enabled = true) {
  return useInfiniteQuery({
    queryKey: qk.inboxList(q),
    initialPageParam: 1,
    queryFn: ({ pageParam }) => api.listInbox({ ...q, page: pageParam }),
    getNextPageParam: (last) => (last.page * last.page_size < last.total ? last.page + 1 : undefined),
    enabled,
    staleTime: 0,
    refetchOnMount: 'always',
  });
}

export function useSaveSettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (mutate: (s: SettingsBody) => SettingsBody) => patchSettings(mutate),
    onSuccess: (res) => {
      qc.setQueryData(qk.settings, res);
      void qc.invalidateQueries({ queryKey: qk.tree });
      void qc.invalidateQueries({ queryKey: qk.trainSummary });
      void qc.invalidateQueries({ queryKey: qk.trainHeads });
    },
  });
}
