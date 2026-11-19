import type { ReactNode } from "react";
import { AlertTriangle, CheckCircle2, CircleDashed, Info, Loader2, MinusCircle, XCircle } from "lucide-react";
import type { ClaimType, Outcome } from "@/lib/types";

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {subtitle ? <p className="mt-1 text-sm text-ink-2">{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap gap-2">{actions}</div> : null}
    </div>
  );
}

export function Button({
  children,
  variant = "primary",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "ghost" }) {
  const styles = {
    primary: "bg-accent text-white hover:opacity-90 disabled:opacity-50",
    secondary: "border border-line-strong bg-surface text-ink hover:bg-surface-2 disabled:opacity-50",
    ghost: "text-ink-2 hover:bg-surface-2 hover:text-ink disabled:opacity-50",
  }[variant];
  return (
    <button
      type="button"
      {...props}
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${styles} ${props.className ?? ""}`}
    >
      {children}
    </button>
  );
}

export function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="mt-8">
      <div className="mb-3 flex items-baseline justify-between gap-4">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-muted">{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="card flex flex-col items-center px-6 py-14 text-center">
      <CircleDashed className="mb-3 h-6 w-6 text-muted" aria-hidden />
      <p className="font-medium">{title}</p>
      {children ? <div className="mt-2 max-w-md text-sm text-ink-2">{children}</div> : null}
    </div>
  );
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <div role="alert" className="flex items-start gap-2 rounded-lg border border-line bg-surface px-3 py-2 text-sm">
      <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-critical" aria-hidden />
      <span>{message}</span>
    </div>
  );
}

export function Spinner({ label }: { label: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm text-ink-2">
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
      {label}
    </span>
  );
}

const CLAIM_STYLE: Record<ClaimType, { label: string; className: string }> = {
  fact: { label: "Fact", className: "bg-surface-2 text-ink" },
  inference: { label: "Inference", className: "bg-accent-wash text-accent-ink" },
  forecast: { label: "Forecast", className: "border border-dashed border-line-strong text-ink-2" },
  assumption: { label: "Assumption", className: "border border-line-strong text-ink-2" },
  recommendation: { label: "Recommendation", className: "bg-accent text-white" },
};

export function ClaimBadge({ type }: { type: ClaimType }) {
  const style = CLAIM_STYLE[type];
  return (
    <span className={`inline-flex shrink-0 items-center rounded px-1.5 py-0.5 text-[11px] font-medium ${style.className}`}>
      {style.label}
    </span>
  );
}

const OUTCOME: Record<Outcome, { label: string; icon: ReactNode }> = {
  answered: { label: "Answered", icon: <CheckCircle2 className="h-4 w-4 text-good" aria-hidden /> },
  partial: { label: "Partly answered", icon: <AlertTriangle className="h-4 w-4 text-serious" aria-hidden /> },
  insufficient_data: { label: "Insufficient data", icon: <MinusCircle className="h-4 w-4 text-serious" aria-hidden /> },
  unsupported: { label: "Not answerable from this data", icon: <Info className="h-4 w-4 text-muted" aria-hidden /> },
};

export function OutcomeBadge({ outcome }: { outcome: Outcome }) {
  const style = OUTCOME[outcome];
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-0.5 text-xs font-medium">
      {style.icon}
      {style.label}
    </span>
  );
}

export function Pill({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex items-center rounded-full bg-surface-2 px-2 py-0.5 text-[11px] font-medium text-ink-2">
      {children}
    </span>
  );
}
