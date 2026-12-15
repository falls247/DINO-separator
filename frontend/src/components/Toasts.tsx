import { useToasts } from '../stores';

const tone = { info: 'border-border', success: 'border-ok', error: 'border-danger' } as const;

export function Toasts() {
  const { toasts, dismiss } = useToasts();
  return (
    <div className="pointer-events-none fixed right-4 bottom-4 z-[60] flex w-96 max-w-[90vw] flex-col gap-2" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} role={t.kind === 'error' ? 'alert' : 'status'} className={`pointer-events-auto rounded-md border-l-4 border bg-surface px-3 py-2 shadow-lg ${tone[t.kind]}`}>
          <div className="flex items-start gap-2">
            <p className="flex-1 font-medium">{t.text}</p>
            {t.actionLabel && (
              <button
                type="button"
                className="rounded border border-accent px-2 py-0.5 text-xs font-semibold text-accent hover:bg-accent-soft"
                onClick={() => {
                  t.onAction?.();
                  dismiss(t.id);
                }}
              >
                {t.actionLabel}
              </button>
            )}
            <button type="button" aria-label="通知を閉じる" className="text-muted hover:text-fg" onClick={() => dismiss(t.id)}>
              ✕
            </button>
          </div>
          {t.detail && t.detail.length > 0 && (
            <ul className="mt-1 max-h-32 list-disc overflow-auto pl-5 text-xs text-muted">
              {t.detail.map((d, i) => (
                <li key={i}>{d}</li>
              ))}
            </ul>
          )}
        </div>
      ))}
    </div>
  );
}
