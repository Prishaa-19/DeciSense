"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { FileSpreadsheet, Sparkles, Upload } from "lucide-react";
import { api, errorMessage } from "@/lib/api";
import type { DatasetSummary } from "@/lib/types";
import { bytes, day } from "@/lib/format";
import { DEMO, DEMO_NOTICE, MAX_UPLOAD_MB } from "@/lib/demo";
import { Button, EmptyState, ErrorNote, PageHeader, Pill, Spinner } from "@/components/ui";

export default function DatasetsPage() {
  const [datasets, setDatasets] = useState<DatasetSummary[] | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const load = useCallback(() => {
    api.listDatasets().then(setDatasets).catch((e) => setError(errorMessage(e)));
  }, []);
  useEffect(load, [load]);

  async function upload(file: File) {
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
      setError(`The file is larger than the ${MAX_UPLOAD_MB} MB limit.`);
      return;
    }
    setBusy(`Uploading and profiling ${file.name}…`);
    setError(null);
    try {
      const dataset = await api.uploadDataset(file);
      window.location.href = `/datasets/${dataset.id}`;
    } catch (e) {
      setError(errorMessage(e));
      setBusy(null);
    }
  }

  async function sample() {
    setBusy("Loading the synthetic retail dataset…");
    setError(null);
    try {
      const dataset = await api.loadSample();
      window.location.href = `/datasets/${dataset.id}`;
    } catch (e) {
      setError(errorMessage(e));
      setBusy(null);
    }
  }

  return (
    <div>
      <PageHeader title="Datasets" subtitle="Upload a CSV or Excel file. It is validated, typed and profiled before any question is asked." />

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const file = e.dataTransfer.files[0];
          if (file) void upload(file);
        }}
        className={`card flex flex-col items-center gap-3 border-dashed px-6 py-10 text-center transition ${dragging ? "border-accent bg-accent-wash" : ""}`}
      >
        <Upload className="h-6 w-6 text-accent" aria-hidden />
        <p className="font-medium">Drop a .csv or .xlsx file here</p>
        <p className="text-sm text-ink-2">Up to {MAX_UPLOAD_MB} MB. Nothing in the file is changed silently: every transformation is listed on the profile.</p>
        {DEMO ? <p className="max-w-xl text-xs text-muted">{DEMO_NOTICE}</p> : null}
        <div className="mt-2 flex flex-wrap justify-center gap-2">
          <Button onClick={() => input.current?.click()} disabled={busy !== null}>
            <FileSpreadsheet className="h-4 w-4" /> Choose file
          </Button>
          <Button variant="secondary" onClick={() => void sample()} disabled={busy !== null}>
            <Sparkles className="h-4 w-4" /> Use the sample dataset
          </Button>
        </div>
        <input
          ref={input}
          type="file"
          accept=".csv,.xlsx"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void upload(file);
            e.target.value = "";
          }}
        />
        {busy ? <Spinner label={busy} /> : null}
      </div>
      {error ? <div className="mt-4"><ErrorNote message={error} /></div> : null}

      <h2 className="mt-10 mb-3 text-sm font-semibold uppercase tracking-wide text-muted">Your datasets</h2>
      {datasets === null ? (
        <Spinner label="Loading…" />
      ) : datasets.length === 0 ? (
        <EmptyState title="No datasets yet">Upload a file above, or start with the synthetic retail sample.</EmptyState>
      ) : (
        <div className="card overflow-x-auto">
          <table className="w-full min-w-[640px] text-sm">
            <thead className="text-left text-xs text-muted">
              <tr>
                <th className="px-4 py-2 font-medium">Name</th>
                <th className="px-4 py-2 font-medium">Rows</th>
                <th className="px-4 py-2 font-medium">Columns</th>
                <th className="px-4 py-2 font-medium">Size</th>
                <th className="px-4 py-2 font-medium">Added</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((d) => (
                <tr key={d.id} className="border-t border-line hover:bg-surface-2">
                  <td className="px-4 py-2.5">
                    <Link href={`/datasets/${d.id}`} className="font-medium hover:text-accent-ink">
                      {d.name}
                    </Link>
                    <span className="ml-2 text-xs text-muted">{d.filename}</span>
                    {d.is_synthetic ? <span className="ml-2"><Pill>synthetic</Pill></span> : null}
                  </td>
                  <td className="tabular px-4 py-2.5">{d.row_count.toLocaleString()}</td>
                  <td className="tabular px-4 py-2.5">{d.column_count}</td>
                  <td className="tabular px-4 py-2.5 text-ink-2">{bytes(d.size_bytes)}</td>
                  <td className="px-4 py-2.5 text-ink-2">{day(d.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
