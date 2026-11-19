"use client";

import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  Check,
  ChevronDown,
  CircleDot,
  Database,
  FileSearch,
  HelpCircle,
  ListChecks,
  Loader2,
  Minus,
  Sigma,
  TriangleAlert,
  X,
} from "lucide-react";
import { api, errorMessage } from "@/lib/api";
import type {
  AnalysisRecord,
  Confidence,
  Evidence,
  Explanation,
  ExplanationStep,
  Finding,
  ProgressStep,
  Recommendation,
} from "@/lib/types";
import { humanize, seconds } from "@/lib/format";
import { ChartCard } from "./chart";
import { Button, ClaimBadge, ErrorNote, OutcomeBadge, Pill, Section } from "./ui";

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

export function AnalysisView({ analysisId, onFinished }: { analysisId: string; onFinished?: () => void }) {
  const [record, setRecord] = useState<AnalysisRecord | null>(null);
  const [evidence, setEvidence] = useState<Evidence[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    setRecord(null);
    setEvidence([]);
    setError(null);

    async function poll() {
      try {
        const next = await api.getAnalysis(analysisId);
        if (stopped) return;
        setRecord(next);
        if (TERMINAL.has(next.status)) {
          const loaded = await api.getEvidence(analysisId);
          if (!stopped) setEvidence(loaded.evidence);
          onFinished?.();
          return;
        }
        timer = setTimeout(poll, 800);
      } catch (e) {
        if (!stopped) setError(errorMessage(e));
      }
    }
    void poll();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysisId]);

  if (error) return <ErrorNote message={error} />;
  if (!record) return <ProgressSkeleton />;

  const running = !TERMINAL.has(record.status);
  const result = record.result;

  return (
    <article aria-live="polite">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-xs font-medium uppercase tracking-wide text-muted">Question</p>
          <h2 className="mt-1 text-xl font-semibold tracking-tight">{record.question}</h2>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-ink-2">
          {result ? <OutcomeBadge outcome={result.outcome} /> : null}
          {record.plan ? <Pill>{record.plan.planner === "llm" ? "LLM plan" : "Rule-based plan"}</Pill> : null}
          {record.duration_ms ? <Pill>{seconds(record.duration_ms)}</Pill> : null}
          {running ? (
            <Button variant="ghost" onClick={() => void api.cancel(record.id).catch(() => undefined)}>
              <X className="h-4 w-4" /> Cancel
            </Button>
          ) : null}
        </div>
      </header>

      <Progress steps={record.progress} running={running} />

      {record.status === "failed" ? (
        <div className="mt-6">
          <ErrorNote message={record.error ?? "The analysis failed."} />
        </div>
      ) : null}
      {record.status === "cancelled" ? <p className="mt-6 text-sm text-ink-2">This analysis was cancelled.</p> : null}

      {result ? (
        <>
          <section className="card mt-6 p-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <h3 className="text-sm font-semibold uppercase tracking-wide text-muted">Answer</h3>
              {result.answer_authored_by === "llm" ? <Pill>Worded by LLM · verified against evidence</Pill> : null}
            </div>
            <p className="mt-3 max-w-4xl text-[15px] leading-7">{result.executive_answer}</p>
            {result.confidence ? <ConfidencePanel confidence={result.confidence} /> : null}
          </section>

          {result.recommendations.length ? (
            <Section title="Recommendations">
              <div className="space-y-3">
                {result.recommendations.map((rec) => (
                  <RecommendationCard key={rec.id} analysisId={record.id} rec={rec} />
                ))}
              </div>
            </Section>
          ) : null}

          {result.findings.length ? (
            <Section title="Key findings" aside={<span className="text-xs text-muted">{result.findings.length} verified statements</span>}>
              <FindingsList findings={result.findings} evidence={evidence} />
            </Section>
          ) : null}

          {result.charts.length ? (
            <Section title="Charts">
              <div className="grid gap-4 lg:grid-cols-2">
                {result.charts.map((chart) => (
                  <ChartCard key={chart.id} spec={chart} />
                ))}
              </div>
            </Section>
          ) : null}

          {result.limitations.length || result.assumptions.length ? (
            <Section title="Limits of this answer">
              <div className="card divide-y divide-line">
                {result.limitations.map((item) => (
                  <p key={item} className="flex gap-2 px-4 py-2.5 text-sm text-ink-2">
                    <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-serious" aria-hidden />
                    {item}
                  </p>
                ))}
                {result.assumptions.map((item) => (
                  <p key={item} className="flex gap-2 px-4 py-2.5 text-sm text-ink-2">
                    <span className="mt-0.5"><ClaimBadge type="assumption" /></span>
                    {item}
                  </p>
                ))}
              </div>
            </Section>
          ) : null}

          <Inspector record={record} evidence={evidence} />
        </>
      ) : null}
    </article>
  );
}

function ProgressSkeleton() {
  return (
    <div className="card flex items-center gap-2 p-5 text-sm text-ink-2">
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Loading analysis…
    </div>
  );
}

function StepIcon({ status }: { status: ProgressStep["status"] }) {
  if (status === "done") return <Check className="h-4 w-4 text-good" aria-label="done" />;
  if (status === "running") return <Loader2 className="h-4 w-4 animate-spin text-accent" aria-label="running" />;
  if (status === "failed") return <X className="h-4 w-4 text-critical" aria-label="failed" />;
  if (status === "skipped") return <Minus className="h-4 w-4 text-muted" aria-label="skipped" />;
  return <CircleDot className="h-4 w-4 text-line-strong" aria-label="pending" />;
}

function Progress({ steps, running }: { steps: ProgressStep[]; running: boolean }) {
  const [open, setOpen] = useState(false);
  const done = steps.filter((s) => s.status === "done").length;
  const visible = running || open;
  return (
    <section className="mt-5">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-2 text-sm text-ink-2 hover:text-ink"
        aria-expanded={visible}
      >
        <ListChecks className="h-4 w-4" aria-hidden />
        {running ? "Investigating…" : `Investigation: ${done} of ${steps.length} steps completed`}
        {running ? null : <ChevronDown className={`h-4 w-4 transition ${open ? "rotate-180" : ""}`} aria-hidden />}
      </button>
      {visible ? (
        <ol className="card mt-3 divide-y divide-line">
          {steps.map((step) => (
            <li key={step.key} className="flex items-center gap-3 px-4 py-2 text-sm">
              <StepIcon status={step.status} />
              <span className={step.status === "pending" ? "text-muted" : ""}>{step.label}</span>
            </li>
          ))}
        </ol>
      ) : null}
    </section>
  );
}

function ConfidencePanel({ confidence }: { confidence: Confidence }) {
  const [open, setOpen] = useState(false);
  const percent = Math.round(confidence.score * 100);
  return (
    <div className="mt-5 border-t border-line pt-4">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full flex-wrap items-center gap-3 text-left"
        aria-expanded={open}
      >
        <span className="text-sm font-medium">Confidence: {confidence.level}</span>
        <span className="h-2 w-40 overflow-hidden rounded-full bg-accent-wash" aria-hidden>
          <span className="block h-full rounded-full bg-accent" style={{ width: `${percent}%` }} />
        </span>
        <span className="tabular text-sm text-ink-2">{confidence.score.toFixed(2)}</span>
        <span className="text-xs text-muted">computed from {confidence.factors.length} factors, not self-reported</span>
        <ChevronDown className={`ml-auto h-4 w-4 text-ink-2 transition ${open ? "rotate-180" : ""}`} aria-hidden />
      </button>
      {open ? (
        <table className="mt-3 w-full text-sm">
          <thead className="text-left text-xs text-muted">
            <tr>
              <th className="py-1 font-medium">Factor</th>
              <th className="py-1 font-medium">Score</th>
              <th className="py-1 font-medium">Weight</th>
              <th className="hidden py-1 font-medium sm:table-cell">Why</th>
            </tr>
          </thead>
          <tbody>
            {confidence.factors.map((f) => (
              <tr key={f.name} className="border-t border-line align-top">
                <td className="py-1.5 pr-3">{f.name}</td>
                <td className="tabular py-1.5 pr-3">{f.score.toFixed(2)}</td>
                <td className="tabular py-1.5 pr-3 text-ink-2">{f.weight.toFixed(2)}</td>
                <td className="hidden py-1.5 text-ink-2 sm:table-cell">{f.explanation}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </div>
  );
}

const FINDINGS_SHOWN = 6;

function FindingsList({ findings, evidence }: { findings: Finding[]; evidence: Evidence[] }) {
  const titles = useMemo(() => Object.fromEntries(evidence.map((e) => [e.id, e.title])), [evidence]);
  const [all, setAll] = useState(false);
  // Findings arrive ordered by importance; the rest stay one click away.
  const shown = all ? findings : findings.slice(0, FINDINGS_SHOWN);
  return (
    <>
    <ul className="card divide-y divide-line">
      {shown.map((f) => (
        <li key={f.id} className="px-4 py-3">
          <div className="flex items-start gap-3">
            <ClaimBadge type={f.type} />
            <div className="min-w-0 flex-1">
              <p className="text-sm leading-6">{f.statement}</p>
              <p className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted">
                {f.evidence_ids.map((id) => (
                  <a key={id} href={`#${id}`} className="inline-flex items-center gap-1 hover:text-accent-ink">
                    <FileSearch className="h-3 w-3" aria-hidden />
                    {titles[id] ?? id}
                  </a>
                ))}
                {f.derived_from.length ? <span>combines {f.derived_from.join(", ")}</span> : null}
              </p>
              {f.caveats.length ? (
                <ul className="mt-1.5 space-y-0.5 text-xs text-ink-2">
                  {f.caveats.slice(0, 3).map((c) => (
                    <li key={c}>· {c}</li>
                  ))}
                </ul>
              ) : null}
            </div>
            <span className="tabular shrink-0 text-xs text-muted">{f.id}</span>
          </div>
        </li>
      ))}
    </ul>
    {findings.length > FINDINGS_SHOWN ? (
      <button
        type="button"
        onClick={() => setAll((a) => !a)}
        className="mt-2 text-sm font-medium text-accent-ink hover:underline"
        aria-expanded={all}
      >
        {all ? "Show fewer" : `Show all ${findings.length} findings`}
      </button>
    ) : null}
    </>
  );
}

function RecommendationCard({ analysisId, rec }: { analysisId: string; rec: Recommendation }) {
  const [why, setWhy] = useState<Explanation | null>(null);
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function toggleWhy() {
    setOpen((o) => !o);
    if (!why && !open) {
      try {
        setWhy(await api.explain(analysisId, rec.id));
      } catch (e) {
        setError(errorMessage(e));
      }
    }
  }

  return (
    <div className="card p-4">
      <div className="flex items-start gap-3">
        <span className="tabular grid h-6 w-6 shrink-0 place-items-center rounded-full bg-accent text-xs font-semibold text-white">
          {rec.priority}
        </span>
        <div className="min-w-0 flex-1">
          <p className="font-medium leading-6">{rec.action}</p>
          <p className="mt-1 text-sm text-ink-2">{rec.reason}</p>
          <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-3">
            <div>
              <dt className="text-xs font-medium text-muted">Expected impact</dt>
              <dd className="mt-0.5">{rec.expected_impact}</dd>
              {rec.impact ? (
                <dd className="mt-1 text-xs text-muted">
                  <Sigma className="mr-1 inline h-3 w-3" aria-hidden />
                  {rec.impact.formula}
                </dd>
              ) : null}
            </div>
            <div>
              <dt className="text-xs font-medium text-muted">Risk</dt>
              <dd className="mt-0.5 text-ink-2">{rec.risk}</dd>
            </div>
            <div>
              <dt className="text-xs font-medium text-muted">Monitor</dt>
              <dd className="mt-0.5 text-ink-2">
                <ul className="space-y-0.5">
                  {rec.monitor.map((m) => (
                    <li key={m}>· {m}</li>
                  ))}
                </ul>
              </dd>
            </div>
          </dl>
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-muted">
            <Button variant="secondary" className="!px-2.5 !py-1 text-xs" onClick={() => void toggleWhy()} aria-expanded={open}>
              <HelpCircle className="h-3.5 w-3.5" /> Why?
            </Button>
            <span>Confidence {rec.confidence.toFixed(2)}</span>
            <span>· rule: {humanize(rec.rule)}</span>
            {rec.authored_by === "llm" ? <span>· worded by LLM, verified</span> : null}
          </div>
          {open ? (
            <div className="mt-3">
              {error ? <ErrorNote message={error} /> : why ? <WhyChains explanation={why} /> : <span className="text-sm text-ink-2">Tracing…</span>}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}

const STEP_LABEL: Record<ExplanationStep["kind"], string> = {
  recommendation: "Recommendation",
  finding: "Finding",
  evidence: "Evidence",
  tool_call: "Calculation",
  dataset: "Dataset",
};

function WhyChains({ explanation }: { explanation: Explanation }) {
  // Chains share the recommendation; group them by finding to avoid repetition.
  const byFinding = new Map<string, ExplanationStep[][]>();
  for (const chain of explanation.chains) {
    const finding = chain[1];
    if (!finding) continue;
    byFinding.set(finding.id, [...(byFinding.get(finding.id) ?? []), chain]);
  }
  return (
    <ol className="space-y-3 rounded-lg border border-line bg-surface-2 p-3">
      {[...byFinding.values()].map((chains) => {
        const finding = chains[0]![1]!;
        return (
          <li key={finding.id} className="text-sm">
            <p className="flex gap-2">
              <span className="shrink-0 text-xs font-medium text-muted">{STEP_LABEL.finding}</span>
              <span>{finding.label}</span>
            </p>
            {chains.map((chain) => {
              const [, , evidence, call, dataset] = chain;
              if (!evidence || !call || !dataset) return null;
              const queries = (call.detail.queries as string[] | undefined) ?? [];
              return (
                <div key={evidence.id} className="mt-2 ml-4 border-l border-line-strong pl-3 text-xs text-ink-2">
                  <p className="flex flex-wrap items-center gap-1.5">
                    <FileSearch className="h-3 w-3" aria-hidden />
                    <span className="font-medium text-ink">{evidence.label}</span>
                    <ArrowRight className="h-3 w-3" aria-hidden />
                    <span>
                      {String(call.label)} v{String(call.detail.tool_version ?? "")}
                    </span>
                    <ArrowRight className="h-3 w-3" aria-hidden />
                    <Database className="h-3 w-3" aria-hidden />
                    <span>{dataset.label}</span>
                    <span className="font-mono text-muted">#{String(dataset.detail.content_hash ?? "").slice(0, 12)}</span>
                  </p>
                  {queries.length ? (
                    <details className="mt-1">
                      <summary className="cursor-pointer text-muted hover:text-ink">SQL executed ({queries.length})</summary>
                      <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap rounded bg-surface p-2 font-mono text-[11px]">
                        {queries.join(";\n\n")}
                      </pre>
                    </details>
                  ) : null}
                </div>
              );
            })}
          </li>
        );
      })}
    </ol>
  );
}

function Inspector({ record, evidence }: { record: AnalysisRecord; evidence: Evidence[] }) {
  const [tab, setTab] = useState<"evidence" | "trace" | "plan">("evidence");
  const tabs = [
    { key: "evidence", label: `Evidence (${evidence.length})` },
    { key: "trace", label: `Execution trace (${record.trace.length})` },
    { key: "plan", label: "Plan & review" },
  ] as const;
  return (
    <Section title="Inspect the analysis">
      <div className="mb-3 flex flex-wrap gap-1" role="tablist">
        {tabs.map((t) => (
          <button
            key={t.key}
            role="tab"
            aria-selected={tab === t.key}
            onClick={() => setTab(t.key)}
            className={`rounded-md px-3 py-1.5 text-sm ${tab === t.key ? "bg-surface-2 font-medium text-ink" : "text-ink-2 hover:text-ink"}`}
          >
            {t.label}
          </button>
        ))}
      </div>
      {tab === "evidence" ? <EvidenceList evidence={evidence} /> : null}
      {tab === "trace" ? <TraceList record={record} /> : null}
      {tab === "plan" ? <PlanView record={record} /> : null}
    </Section>
  );
}

function EvidenceList({ evidence }: { evidence: Evidence[] }) {
  if (!evidence.length) return <p className="text-sm text-ink-2">No calculation produced evidence for this question.</p>;
  return (
    <div className="space-y-2">
      {evidence.map((e) => {
        const p = e.provenance;
        const input = Object.fromEntries(Object.entries(p?.input ?? {}).filter(([k]) => k !== "dataset_id"));
        return (
          <details key={e.id} id={e.id} className="card scroll-mt-20 px-4 py-3">
            <summary className="flex cursor-pointer flex-wrap items-center gap-2 text-sm">
              <span className="font-medium">{e.title}</span>
              <Pill>{humanize(e.type)}</Pill>
              <span className="text-xs text-muted">{e.id}</span>
              {p ? <span className="ml-auto text-xs text-muted">{p.tool} v{p.tool_version} · {seconds(p.duration_ms)}</span> : null}
            </summary>
            {p ? (
              <div className="mt-3 grid gap-3 text-xs lg:grid-cols-2">
                <div>
                  <p className="mb-1 font-medium text-muted">Inputs</p>
                  <pre className="overflow-auto rounded bg-surface-2 p-2 font-mono text-[11px]">{JSON.stringify(input, null, 2)}</pre>
                  <p className="mt-2 text-muted">
                    Dataset version <span className="font-mono">{p.dataset_version.slice(0, 16)}…</span>
                  </p>
                </div>
                <div>
                  <p className="mb-1 font-medium text-muted">SQL executed ({p.queries.length})</p>
                  <pre className="max-h-60 overflow-auto whitespace-pre-wrap rounded bg-surface-2 p-2 font-mono text-[11px]">
                    {p.queries.join(";\n\n") || "(no query: computed from the stored profile)"}
                  </pre>
                </div>
              </div>
            ) : null}
          </details>
        );
      })}
    </div>
  );
}

function TraceList({ record }: { record: AnalysisRecord }) {
  return (
    <div className="card">
      <ol className="divide-y divide-line">
        {record.trace.map((event) => (
          <li key={event.seq} className="flex flex-wrap items-baseline gap-x-3 gap-y-1 px-4 py-2 text-sm">
            <span className="tabular w-6 text-xs text-muted">{event.seq}</span>
            <span className="w-28 shrink-0 text-xs font-medium text-ink-2">{humanize(event.agent)}</span>
            <span className="text-xs text-muted">{humanize(event.kind)}</span>
            <span className={`min-w-0 flex-1 ${event.status === "error" ? "text-critical-ink" : ""}`}>{event.title}</span>
            {event.duration_ms != null ? <span className="tabular text-xs text-muted">{seconds(event.duration_ms)}</span> : null}
          </li>
        ))}
      </ol>
      {record.metadata ? (
        <p className="border-t border-line px-4 py-2 text-xs text-muted">
          DeciSense {record.metadata.app_version} · LLM: {record.metadata.llm_provider}
          {record.metadata.llm_models_used.length ? ` (${record.metadata.llm_models_used.join(", ")})` : ""} · tools via{" "}
          {record.metadata.tool_transport.toUpperCase()} · trace shows actions taken, never model reasoning text
        </p>
      ) : null}
    </div>
  );
}

function PlanView({ record }: { record: AnalysisRecord }) {
  const plan = record.plan;
  if (!plan) return null;
  return (
    <div className="space-y-4">
      <div className="card overflow-x-auto">
        <table className="w-full min-w-[640px] text-sm">
          <thead className="text-left text-xs text-muted">
            <tr>
              <th className="px-4 py-2 font-medium">Step</th>
              <th className="px-4 py-2 font-medium">Agent</th>
              <th className="px-4 py-2 font-medium">Tool</th>
              <th className="px-4 py-2 font-medium">Why</th>
            </tr>
          </thead>
          <tbody>
            {plan.tasks.map((t) => (
              <tr key={t.id} className="border-t border-line align-top">
                <td className="px-4 py-2">
                  {t.title}
                  {t.origin === "critic_followup" ? <span className="ml-2"><Pill>added by critic</Pill></span> : null}
                  {!t.required ? <span className="ml-2 text-xs text-muted">optional</span> : null}
                </td>
                <td className="px-4 py-2 text-ink-2">{humanize(t.agent)}</td>
                <td className="px-4 py-2 font-mono text-xs">{t.tool}</td>
                <td className="px-4 py-2 text-ink-2">{t.rationale}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {record.critiques.map((c) => (
        <div key={c.iteration} className="card px-4 py-3 text-sm">
          <p className="font-medium">
            Critic review {c.iteration}: {c.passed ? "passed" : "follow-up needed"}{" "}
            <span className="tabular font-normal text-ink-2">(score {c.score.toFixed(2)})</span>
          </p>
          {c.issues.length ? (
            <ul className="mt-1 space-y-0.5 text-ink-2">
              {c.issues.map((i, n) => (
                <li key={n}>
                  · <span className="text-xs text-muted">{i.severity}</span> {i.message}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-ink-2">No issues.</p>
          )}
        </div>
      ))}
      {plan.notes.length ? (
        <ul className="text-sm text-ink-2">
          {plan.notes.map((n) => (
            <li key={n}>· {n}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
