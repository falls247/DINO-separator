import { useSaveSettings } from '../api/queries';
import { errorMessage } from '../api/client';
import type { Theme } from '../api/types';
import { toast, useUi } from '../stores';

const OPTIONS: { v: Theme; label: string }[] = [
  { v: 'light', label: 'ライト' },
  { v: 'dark', label: 'ダーク' },
  { v: 'system', label: 'OS' },
];

export function ThemeToggle() {
  const theme = useUi((s) => s.theme);
  const setTheme = useUi((s) => s.setTheme);
  const save = useSaveSettings();
  const choose = (v: Theme) => {
    const prev = theme;
    setTheme(v);
    save.mutate(
      (s) => ({ ...s, ui: { ...s.ui, theme: v } }),
      {
        onError: (e) => {
          setTheme(prev);
          toast.error(`配色を保存できなかった：${errorMessage(e)}`);
        },
      },
    );
  };
  return (
    <div role="radiogroup" aria-label="配色" className="grid grid-cols-3 overflow-hidden rounded-md border border-border text-xs">
      {OPTIONS.map((o) => (
        <button key={o.v} type="button" role="radio" aria-checked={theme === o.v} onClick={() => choose(o.v)} className={`px-1 py-1 ${theme === o.v ? 'bg-accent text-accent-fg font-semibold' : 'bg-surface text-fg hover:bg-surface2'}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}
