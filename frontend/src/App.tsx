import { Navigate, NavLink, Outlet, Route, Routes } from 'react-router-dom';
import { Toasts } from './components/Toasts';
import { ThemeSync } from './theme/ThemeSync';
import { ThemeToggle } from './theme/ThemeToggle';
import { KeyboardHelp } from './components/KeyboardHelp';
import { HistoryPage } from './features/history/HistoryPage';
import { InboxPage } from './features/inbox/InboxPage';
import { LibraryPage } from './features/library/LibraryPage';
import { SettingsPage } from './features/settings/SettingsPage';
import { TrainingPage } from './features/training/TrainingPage';
import { useResumeJobs } from './hooks/useResumeJobs';
import { useUi } from './stores';
import { useEffect } from 'react';

const NAV = [
  { to: '/library', label: 'ライブラリ', step: '1' },
  { to: '/training', label: '学習', step: '2' },
  { to: '/inbox', label: '受信箱・選別', step: '3' },
  { to: '/history', label: '履歴', step: '' },
  { to: '/settings', label: '設定', step: '' },
];

function Shell() {
  const setHelpOpen = useUi((s) => s.setHelpOpen);
  useResumeJobs();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.key === '?' && !(t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) setHelpOpen(true);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setHelpOpen]);
  return (
    <div className="flex h-full">
      <nav aria-label="メイン" className="flex w-44 shrink-0 flex-col border-r border-border bg-surface">
        <div className="px-4 py-3">
          <div className="text-[15px] font-bold tracking-tight">DINO-separator</div>
          <div className="text-[11px] text-muted">画像の振り分け</div>
        </div>
        <ul className="flex-1 space-y-0.5 px-2">
          {NAV.map((n) => (
            <li key={n.to}>
              <NavLink
                to={n.to}
                className={({ isActive }) => `flex items-center gap-2 rounded-md px-2.5 py-1.5 font-medium ${isActive ? 'bg-accent-soft text-accent' : 'text-fg hover:bg-surface2'}`}
              >
                <span aria-hidden="true" className="inline-flex h-4 w-4 items-center justify-center rounded-full border border-current text-[10px]">{n.step || '·'}</span>
                {n.label}
              </NavLink>
            </li>
          ))}
        </ul>
        <div className="space-y-2 border-t border-border p-3">
          <ThemeToggle />
          <button type="button" onClick={() => setHelpOpen(true)} className="w-full rounded-md border border-border px-2 py-1 text-xs text-muted hover:bg-surface2">
            キーボード操作（<kbd>?</kbd>）
          </button>
        </div>
      </nav>
      <main className="min-w-0 flex-1 overflow-hidden">
        <Outlet />
      </main>
    </div>
  );
}

export default function App() {
  const helpOpen = useUi((s) => s.helpOpen);
  const setHelpOpen = useUi((s) => s.setHelpOpen);
  return (
    <>
      <ThemeSync />
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<Navigate to="/library" replace />} />
          <Route path="/library" element={<LibraryPage />} />
          <Route path="/training" element={<TrainingPage />} />
          <Route path="/inbox" element={<InboxPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/library" replace />} />
        </Route>
      </Routes>
      {helpOpen && <KeyboardHelp onClose={() => setHelpOpen(false)} />}
      <Toasts />
    </>
  );
}
