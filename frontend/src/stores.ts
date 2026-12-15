import { create } from 'zustand';
import type { Theme } from './api/types';

export interface Toast {
  id: number;
  kind: 'info' | 'success' | 'error';
  text: string;
  detail?: string[];
  actionLabel?: string;
  onAction?: () => void;
}

interface ToastState {
  toasts: Toast[];
  push: (t: Omit<Toast, 'id'>, ttlMs?: number) => number;
  dismiss: (id: number) => void;
}

let toastSeq = 0;
export const useToasts = create<ToastState>((set, get) => ({
  toasts: [],
  push: (t, ttlMs = 6000) => {
    const id = ++toastSeq;
    set((s) => ({ toasts: [...s.toasts.slice(-4), { ...t, id }] }));
    if (ttlMs > 0) setTimeout(() => get().dismiss(id), ttlMs);
    return id;
  },
  dismiss: (id) => set((s) => ({ toasts: s.toasts.filter((x) => x.id !== id) })),
}));

export const toast = {
  info: (text: string, detail?: string[]) => useToasts.getState().push({ kind: 'info', text, detail }),
  success: (text: string) => useToasts.getState().push({ kind: 'success', text }),
  error: (text: string, detail?: string[]) => useToasts.getState().push({ kind: 'error', text, detail }, 12000),
};

/** 開いているモーダルの数。0 のときだけ受信箱のホットキーを有効にする。 */
interface UiState {
  modalCount: number;
  openModal: () => void;
  closeModal: () => void;
  helpOpen: boolean;
  setHelpOpen: (v: boolean) => void;
  theme: Theme;
  setTheme: (t: Theme) => void;
  /** 実行中ジョブの ID（画面を離れても進捗へ戻れるように保持。再読み込み後は useResumeJobs が GET /api/jobs から取り直す） */
  jobs: { train: string | null; classify: string | null };
  setJob: (kind: 'train' | 'classify', id: string | null) => void;
}

export const useUi = create<UiState>((set) => ({
  modalCount: 0,
  openModal: () => set((s) => ({ modalCount: s.modalCount + 1 })),
  closeModal: () => set((s) => ({ modalCount: Math.max(0, s.modalCount - 1) })),
  helpOpen: false,
  setHelpOpen: (v) => set({ helpOpen: v }),
  theme: 'system',
  setTheme: (theme) => set({ theme }),
  jobs: { train: null, classify: null },
  setJob: (kind, id) => set((s) => ({ jobs: { ...s.jobs, [kind]: id } })),
}));
