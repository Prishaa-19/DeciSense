"use client";

import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { ArrowRight, Trash2, TriangleAlert } from "lucide-react";
import { api, errorMessage } from "@/lib/api";
import type { ColumnProfile, DatasetMeta } from "@/lib/types";
import { bytes, compact, day, humanize } from "@/lib/format";
import { Button, ErrorNote, PageHeader, Pill, Section, Spinner } from "@/components/ui";

const ROLE_LABEL: Record<ColumnProfile["role"], string> = {
  measure: "Measure",
  dimension: "Dimension",
  date: "Date",
  identifier: "Identifier",
  other: "Other",
};

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="card px-4 py-3">
      <p className="text-xs text-muted">{label}</p>
      <p className="mt-1 text-xl font-semibold">{value}</p>
    </div>
  );
}

function ColumnDetail({ column }: { column: ColumnProfile }) {
  if (column.numeric) {
    const n = column.numeric;
    return (
      <span className="tabular text-ink-2">
        min {compact(n.min)} · median {compact(n.median)} · max {compact(n.max)}
      </span>
    );
  }
  if (column.date_min && column.date_max) {
    return <span className="text-ink-2">{day(column.date_min)} – {day(column.date_max)}</span>;
  }
  if (column.top_values.length) {
    return (
      <span className="text-ink-2">
        {column.top_values.slice(0, 4).map((v) => v.value).join(", ")}
        {column.unique_count > 4 ? ` +${column.unique_count - 4} more` : ""}
      </span>
    );
  }
  return <span className="text-muted">{column.unique_count.toLocaleString()} distinct values</span>;
}

export default function DatasetPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [dataset, setDataset] = useState<DatasetMeta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.getDataset(id).then(setDataset).catch((e) => setError(errorMessage(e)));
  }, [id]);

  async function analyse() {
    setBusy(true);
    try {
      const session = await api.createSession(id);
      router.push(`/sessions/${session.id}`);
    } catch (e) {
      setError(errorMessage(e));
      setBusy(false);
    }
  }

  async function remove() {
    if (!window.confirm("Delete this dataset and every analysis of it? This cannot be undone.")) return;
    try {
      await api.deleteDataset(id);
      router.push("/datasets");
    } catch (e) {
      setError(errorMessage(e));
    }
  }

  if (error) return <ErrorNote message={error} />;
  if (!dataset) return <Spinner label="Loading profile…" />;
  const p = dataset.profile;

  return (
    <div>
      <PageHeader
        title={dataset.name}
        subtitle={
          <>
            {dataset.filename} · {bytes(dataset.size_bytes)} · added {day(dataset.created_at)}
            {dataset.is_synthetic ? " · synthetic data" : ""}
          </>
        }
        actions={
          <>
            <Button variant="ghost" onClick={() => void remove()}>
              <Trash2 className="h-4 w-4" /> Delete
            </Button>
            <Button onClick={() => void analyse()} disabled={busy}>
              Ask questions about this data <ArrowRight className="h-4 w-4" />
            </Button>
          </>
        }
      />

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Rows" value={p.row_count.toLocaleString()} />
        <Stat label="Columns" value={String(p.column_count)} />
        <Stat
          label="Date coverage"
          value={p.date_range ? `${day(p.date_range.start)} – ${day(p.date_range.end)}` : "No date column"}
        />
        <Stat label="Duplicate rows" value={p.duplicate_row_count.toLocaleString()} />
      </div>

      {p.warnings.length ? (
        <Section title="Data quality">
          <ul className="card divide-y divide-line">
            {p.warnings.map((w) => (
              <li key={w} className="flex gap-2 px-4 py-2.5 text-sm">
                <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-serious" aria-hidden />
                {w}
              </li>
            ))}
          </ul>
        </Section>
      ) : null}

      <Section title="What can be calculated">
        <div className="flex flex-wrap gap-2">
          {p.metrics.map((m) => (
            <span key={m.name} title={m.description} className="card px-3 py-1.5 text-sm">
              {m.label}
            </span>
          ))}
        </div>
        <p className="mt-2 text-xs text-muted">
          Only these metrics can be computed. A question about anything else is answered with what is missing, not a guess.
        </p>
      </Section>

      <Section title="Columns">
        <div className="card overflow-x-auto">
          <table className="w-full min-w-[760px] text-sm">
            <thead className="text-left text-xs text-muted">
              <tr>
                <th className="px-4 py-2 font-medium">Column</th>
                <th className="px-4 py-2 font-medium">Role</th>
                <th className="px-4 py-2 font-medium">Type</th>
                <th className="px-4 py-2 font-medium">Missing</th>
                <th className="px-4 py-2 font-medium">Distinct</th>
                <th className="px-4 py-2 font-medium">Values</th>
              </tr>
            </thead>
            <tbody>
              {p.columns.map((c) => (
                <tr key={c.name} className="border-t border-line align-top">
                  <td className="px-4 py-2">
                    <span className="font-medium">{c.name}</span>
                    {c.original_name !== c.name ? <span className="ml-2 text-xs text-muted">“{c.original_name}”</span> : null}
                  </td>
                  <td className="px-4 py-2"><Pill>{ROLE_LABEL[c.role]}</Pill></td>
                  <td className="px-4 py-2 text-ink-2">{humanize(c.kind)}</td>
                  <td className="tabular px-4 py-2 text-ink-2">{c.missing_pct ? `${c.missing_pct.toFixed(1)}%` : "—"}</td>
                  <td className="tabular px-4 py-2 text-ink-2">{c.unique_count.toLocaleString()}</td>
                  <td className="px-4 py-2"><ColumnDetail column={c} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      {dataset.transformations.length ? (
        <Section title="Changes made while loading">
          <ul className="card divide-y divide-line text-sm">
            {dataset.transformations.map((t, i) => (
              <li key={i} className="flex gap-3 px-4 py-2">
                <span className="w-32 shrink-0 text-xs text-muted">{humanize(t.step)}</span>
                <span className="text-ink-2">{t.detail}</span>
              </li>
            ))}
          </ul>
        </Section>
      ) : null}
    </div>
  );
}
