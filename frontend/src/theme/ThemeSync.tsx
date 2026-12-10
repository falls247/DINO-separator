import { useEffect } from 'react';
import { useSettings } from '../api/queries';
import { useUi } from '../stores';

/** 設定 API の配色を <html data-theme> へ反映する。ブラウザ側には保存しない（ADR-009）。 */
export function ThemeSync() {
  const { data } = useSettings();
  const theme = useUi((s) => s.theme);
  const setTheme = useUi((s) => s.setTheme);
  const serverTheme = data?.settings.ui.theme;
  useEffect(() => {
    if (serverTheme) setTheme(serverTheme);
  }, [serverTheme, setTheme]);
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const apply = () => {
      document.documentElement.dataset.theme = theme === 'system' ? (mq.matches ? 'dark' : 'light') : theme;
    };
    apply();
    mq.addEventListener('change', apply);
    return () => mq.removeEventListener('change', apply);
  }, [theme]);
  return null;
}
