import type { components } from './schema';

// 型は openapi.json から生成した schema.d.ts の別名。形を変えたい場合はバックエンドと合意する。
type S = components['schemas'];

export type SettingsBody = S['SettingsBody'];
export type SettingsResponse = S['SettingsResponse'];
export type TreeNode = S['TreeNode'];
export type LibraryTree = S['LibraryTreeResponse'];
export type InboxItem = S['InboxItem'];
export type InboxList = S['InboxListResponse'];
export type Candidate = S['CandidateOut'];
export type PredictionDetail = S['PredictionDetailOut'];
export type ItemAction = S['ItemAction'];
export type ItemActionResult = S['ItemActionResult'];
export type UploadResult = S['UploadResult'];
export type Operation = S['Operation'];
export type Job = S['JobResponse'];
export type ModelSummary = S['ModelSummary'];
export type ModelDetail = S['ModelDetail'];
export type TrainSummary = S['TrainSummary'];
export type TrainHeads = S['TrainHeads'];
export type TrainMetrics = S['TrainMetrics'];
export type CvResultsPage = S['CvResultsPage'];
export type CvResultItem = S['CvResultItem'];
export type UndoResponse = S['UndoResponse'];

export type ItemStatus = InboxItem['status'];
export type ItemFlag = NonNullable<InboxItem['flags']>[number];
export type ActionType = ItemAction['type'];
export type ErrorCode = NonNullable<ItemActionResult['code']>;
export type Theme = NonNullable<SettingsBody['ui']['theme']>;
export type InboxSort = 'score_desc' | 'score_asc' | 'filename_asc' | 'filename_desc';

export interface InboxQuery {
  status?: ItemStatus;
  flag?: ItemFlag;
  target?: string;
  min_score?: number;
  max_score?: number;
  sort?: InboxSort;
  page?: number;
  page_size?: number;
}

export function isTerminal(job: Pick<Job, 'state'>): boolean {
  return job.state === 'succeeded' || job.state === 'failed';
}
