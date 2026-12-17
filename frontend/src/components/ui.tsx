import type { ButtonHTMLAttributes, ReactNode } from 'react';

type Variant = 'primary' | 'secondary' | 'danger' | 'ghost';
const variants: Record<Variant, string> = {
  primary: 'bg-accent text-accent-fg border-accent hover:brightness-110 disabled:opacity-45',
  secondary: 'bg-surface text-fg border-border hover:bg-surface2 disabled:opacity-45',
  danger: 'bg-danger-soft text-danger border-danger hover:brightness-95 disabled:opacity-45',
  ghost: 'bg-transparent text-fg border-transparent hover:bg-surface2 disabled:opacity-45',
};

export function Button({ variant = 'secondary', className = '', ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return <button type="button" {...p} className={`inline-flex items-center justify-center gap-1.5 rounded-md border px-3 py-1.5 text-[13px] font-medium whitespace-nowrap ${variants[variant]} ${className}`} />;
}

type Tone = 'neutral' | 'warn' | 'danger' | 'ok' | 'accent' | 'mixed';
const tones: Record<Tone, string> = {
  neutral: 'bg-surface2 text-muted',
  warn: 'bg-warn-soft text-warn',
  danger: 'bg-danger-soft text-danger',
  ok: 'bg-ok-soft text-ok',
  accent: 'bg-accent-soft text-accent',
  mixed: 'bg-mixed-soft text-mixed',
};
export function Badge({ tone = 'neutral', children, title }: { tone?: Tone; children: ReactNode; title?: string }) {
  return (
    <span title={title} className={`inline-flex items-center rounded px-1.5 py-px text-[11px] font-semibold leading-4 ${tones[tone]}`}>
      {children}
    </span>
  );
}

export function ProgressBar({ done, total, label }: { done: number; total: number; label?: string }) {
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-muted tnum">
        <span>{label}</span>
        <span>
          {done.toLocaleString()} / {total.toLocaleString()}（{pct}%）
        </span>
      </div>
      <div role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label={label} className="h-2 overflow-hidden rounded-full bg-surface2">
        <div className="h-full rounded-full bg-accent transition-[width] duration-200" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

/** 総量が分からない読み込み用の不定進捗。経過秒を添えて固まっていないことを示す */
export function IndeterminateProgress({ label, elapsedSec }: { label: string; elapsedSec?: number }) {
  return (
    <div role="status" aria-live="polite">
      <div className="mb-1 flex justify-between text-xs text-muted tnum">
        <span>{label}</span>
        {elapsedSec !== undefined && elapsedSec >= 2 && <span>{elapsedSec} 秒経過</span>}
      </div>
      <div role="progressbar" aria-label={label} className="h-2 overflow-hidden rounded-full bg-surface2">
        <div className="h-full w-full animate-pulse rounded-full bg-accent" />
      </div>
    </div>
  );
}

export function Card({ title, actions, children, className = '' }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-lg border border-border bg-surface ${className}`}>
      {(title || actions) && (
        <header className="flex items-center justify-between gap-2 border-b border-border px-4 py-2.5">
          <h2 className="text-[13px] font-bold">{title}</h2>
          <div className="flex items-center gap-2">{actions}</div>
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function ErrorNote({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const msg = error instanceof Error ? error.message : String(error);
  return (
    <div role="alert" className="flex items-center justify-between gap-3 rounded-md border border-danger bg-danger-soft px-3 py-2 text-danger">
      <span>読み込みに失敗した：{msg}</span>
      {onRetry && (
        <Button onClick={onRetry} className="!py-0.5">
          再試行
        </Button>
      )}
    </div>
  );
}

export function PageHeader({ title, children, sub }: { title: string; sub?: ReactNode; children?: ReactNode }) {
  return (
    <header className="mb-4 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-lg font-bold">{title}</h1>
        {sub && <p className="mt-0.5 text-muted">{sub}</p>}
      </div>
      <div className="flex items-center gap-2">{children}</div>
    </header>
  );
}

export const inputCls = 'rounded-md border border-border bg-surface px-2 py-1 text-[13px] text-fg placeholder:text-muted disabled:opacity-50';

export function pct(v: number | null | undefined, digits = 0): string {
  return v == null ? '—' : `${(v * 100).toFixed(digits)}%`;
}
