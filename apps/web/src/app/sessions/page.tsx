"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api, errorMessage } from "@/lib/api";
import type { Session } from "@/lib/types";
import { when } from "@/lib/format";
import { EmptyState, ErrorNote, PageHeader, Spinner } from "@/components/ui";

export default function SessionsPage() {
  const [sessions, setSessions] = useState<Session[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listSessions().then(setSessions).catch((e) => setError(errorMessage(e)));
  }, []);

  return (
    <div>
      <PageHeader title="Analyses" subtitle="Each session is a set of questions asked about one dataset." />
      {error ? <ErrorNote message={error} /> : null}
      {sessions === null && !error ? <Spinner label="Loading…" /> : null}
      {sessions && sessions.length === 0 ? (
        <EmptyState title="No analyses yet">
          Open a <Link className="text-accent-ink underline" href="/datasets">dataset</Link> and ask a question about it.
        </EmptyState>
      ) : null}
      {sessions && sessions.length ? (
        <ul className="grid gap-3 md:grid-cols-2">
          {sessions.map((s) => (
            <li key={s.id}>
              <Link href={`/sessions/${s.id}`} className="card block p-4 hover:border-line-strong">
                <p className="font-medium">{s.title}</p>
                <p className="mt-1 text-xs text-muted">
                  {s.dataset_name} · {s.analysis_count} question{s.analysis_count === 1 ? "" : "s"} · {when(s.created_at)}
                </p>
                {s.last_question ? <p className="mt-2 truncate text-sm text-ink-2">Latest: {s.last_question}</p> : null}
              </Link>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
