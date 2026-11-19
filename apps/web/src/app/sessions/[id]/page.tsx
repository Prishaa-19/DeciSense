"use client";

import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import { ArrowUp, Database } from "lucide-react";
import { api, errorMessage } from "@/lib/api";
import type { AnalysisSummary, Session } from "@/lib/types";
import { AnalysisView } from "@/components/analysis-view";
import { ErrorNote, OutcomeBadge, Spinner } from "@/components/ui";

const SUGGESTIONS = [
  "Why did revenue decline in Q3?",
  "What is likely to happen to revenue over the next three months?",
  "Did price changes appear to affect demand?",
  "Which products should we prioritize next quarter?",
  "Which customer segments are most valuable?",
  "Were there any unusual weeks in revenue?",
];

function Workspace() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const search = useSearchParams();
  const selected = search.get("analysis");
  const [session, setSession] = useState<Session | null>(null);
  const [history, setHistory] = useState<AnalysisSummary[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    api.listAnalyses(id).then(setHistory).catch(() => undefined);
  }, [id]);

  useEffect(() => {
    api.getSession(id).then(setSession).catch((e) => setError(errorMessage(e)));
    refresh();
  }, [id, refresh]);

  async function ask(text: string) {
    const trimmed = text.trim();
    if (trimmed.length < 3) return;
    setBusy(true);
    setError(null);
    try {
      const { analysis_id } = await api.ask(id, trimmed);
      setQuestion("");
      router.push(`/sessions/${id}?analysis=${analysis_id}`);
      refresh();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  if (error && !session) return <ErrorNote message={error} />;
  if (!session) return <Spinner label="Loading…" />;

  return (
    <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_280px]">
      <div className="min-w-0">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void ask(question);
          }}
          className="card flex items-end gap-2 p-2"
        >
          <label htmlFor="question" className="sr-only">Ask a question about {session.dataset_name}</label>
          <textarea
            id="question"
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void ask(question);
              }
            }}
            placeholder={`Ask about ${session.dataset_name}, e.g. "Why did revenue decline in Q3?"`}
            className="min-h-[52px] flex-1 resize-none bg-transparent px-2 py-1.5 text-[15px] outline-none placeholder:text-muted"
            maxLength={1000}
          />
          <button
            type="submit"
            disabled={busy || question.trim().length < 3}
            className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-accent text-white disabled:opacity-40"
            aria-label="Ask"
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        </form>
        {error ? <div className="mt-3"><ErrorNote message={error} /></div> : null}

        {selected ? (
          <div className="mt-8">
            <AnalysisView key={selected} analysisId={selected} onFinished={refresh} />
          </div>
        ) : (
          <div className="mt-8">
            <p className="text-sm font-medium text-ink-2">Try a question</p>
            <div className="mt-3 flex flex-wrap gap-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => void ask(s)}
                  disabled={busy}
                  className="card px-3 py-2 text-left text-sm hover:border-line-strong disabled:opacity-50"
                >
                  {s}
                </button>
              ))}
            </div>
            <p className="mt-6 max-w-2xl text-sm leading-6 text-ink-2">
              Each question is planned, investigated with deterministic analyses, reviewed by a critic and answered with
              labelled findings, charts and recommendations you can trace to the underlying calculations.
            </p>
          </div>
        )}
      </div>

      <aside className="space-y-4 lg:sticky lg:top-20 lg:self-start">
        <Link href={`/datasets/${session.dataset_id}`} className="card flex items-center gap-3 p-3 hover:border-line-strong">
          <Database className="h-4 w-4 text-accent" aria-hidden />
          <div className="min-w-0">
            <p className="truncate text-sm font-medium">{session.dataset_name}</p>
            <p className="text-xs text-muted">View profile</p>
          </div>
        </Link>
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Questions in this session</p>
          {history.length === 0 ? (
            <p className="text-sm text-ink-2">None yet.</p>
          ) : (
            <ul className="space-y-1">
              {history.map((a) => (
                <li key={a.id}>
                  <Link
                    href={`/sessions/${id}?analysis=${a.id}`}
                    className={`block rounded-lg px-3 py-2 text-sm ${a.id === selected ? "bg-surface-2" : "hover:bg-surface-2"}`}
                  >
                    <span className="line-clamp-2">{a.question}</span>
                    <span className="mt-1 block">
                      {a.outcome ? (
                        <OutcomeBadge outcome={a.outcome} />
                      ) : (
                        <span className="text-xs text-muted">{a.status}</span>
                      )}
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </div>
      </aside>
    </div>
  );
}

export default function SessionPage() {
  return (
    <Suspense fallback={<Spinner label="Loading…" />}>
      <Workspace />
    </Suspense>
  );
}
