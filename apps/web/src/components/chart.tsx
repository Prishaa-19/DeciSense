"use client";

/**
 * Renders a ChartSpec from the API. Every plotted number comes from the spec,
 * which the backend copies from evidence. The only values computed here are
 * positions (the invisible base of a waterfall step), never values shown.
 */

import { useState } from "react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Table2, BarChart3 } from "lucide-react";
import type { ChartSpec } from "@/lib/types";
import { axisTick, valueText } from "@/lib/format";

const HEIGHT = 260;
const AXIS = { stroke: "var(--line-strong)", tickLine: false } as const;
const MARGIN = { top: 8, right: 16, bottom: 4, left: 4 };

type Row = Record<string, string | number | null>;

function TooltipBox({ title, rows }: { title: string; rows: [string, string][] }) {
  return (
    <div className="rounded-lg border border-line bg-surface px-3 py-2 text-xs shadow-sm">
      <p className="mb-1 font-medium text-ink">{title}</p>
      {rows.map(([label, value]) => (
        <p key={label} className="flex justify-between gap-4 text-ink-2">
          <span>{label}</span>
          <span className="tabular text-ink">{value}</span>
        </p>
      ))}
    </div>
  );
}

function makeTooltip(spec: ChartSpec, keys: [string, string][]) {
  function ChartTooltip({ active, payload, label }: { active?: boolean; payload?: { payload: Row }[]; label?: string }) {
    if (!active || !payload?.length) return null;
    const row = payload[0]!.payload;
    const rows = keys
      .filter(([key]) => row[key] !== null && row[key] !== undefined)
      .map(([key, name]): [string, string] => [name, valueText(row[key], key.endsWith("_pct") ? "percent" : spec.unit)]);
    return <TooltipBox title={String(label ?? row[spec.x_key] ?? "")} rows={rows} />;
  }
  return ChartTooltip;
}

function LineView({ spec }: { spec: ChartSpec }) {
  const value = spec.series[0]!;
  const highlight = spec.series.find((s) => s.role === "highlight");
  const Tip = makeTooltip(spec, [
    [value.key, value.label],
    ...(highlight ? ([["expected", "Expected"]] as [string, string][]) : []),
  ]);
  return (
    <ResponsiveContainer width="100%" height={HEIGHT}>
      <LineChart data={spec.data} margin={MARGIN}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey={spec.x_key} {...AXIS} minTickGap={24} />
        <YAxis {...AXIS} axisLine={false} width={56} tickFormatter={(v: number) => axisTick(v, spec.unit)} />
        <Tooltip content={<Tip />} cursor={{ stroke: "var(--line-strong)" }} />
        <Line type="monotone" dataKey={value.key} stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
        {highlight ? (
          <Line
            dataKey={highlight.key}
            stroke="none"
            dot={{ r: 5, fill: "var(--series-2)", stroke: "var(--surface)", strokeWidth: 2 }}
            activeDot={false}
            isAnimationActive={false}
          />
        ) : null}
      </LineChart>
    </ResponsiveContainer>
  );
}

function BarView({ spec }: { spec: ChartSpec }) {
  const series = spec.series;
  const Tip = makeTooltip(spec, series.map((s): [string, string] => [s.key, s.label]));
  const colors = ["var(--series-1)", "var(--series-2)"];
  return (
    <ResponsiveContainer width="100%" height={HEIGHT}>
      <BarChart data={spec.data} margin={MARGIN} barGap={2} barCategoryGap="28%">
        <CartesianGrid vertical={false} />
        <XAxis dataKey={spec.x_key} {...AXIS} interval={0} tick={{ fontSize: 11 }} />
        <YAxis {...AXIS} axisLine={false} width={56} tickFormatter={(v: number) => axisTick(v, spec.unit)} />
        <Tooltip content={<Tip />} cursor={{ fill: "var(--accent-wash)" }} />
        {series.map((s, i) => (
          <Bar key={s.key} dataKey={s.key} fill={colors[i % 2]} maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

function ContributionView({ spec }: { spec: ChartSpec }) {
  const key = spec.series[0]!.key;
  const Tip = makeTooltip(spec, [
    [key, spec.series[0]!.label],
    ["contribution_pct", "Share of total change"],
  ]);
  const height = Math.max(160, spec.data.length * 30 + 40);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={spec.data} layout="vertical" margin={{ ...MARGIN, left: 8 }}>
        <CartesianGrid horizontal={false} />
        <XAxis type="number" {...AXIS} tickFormatter={(v: number) => axisTick(v, spec.unit)} />
        <YAxis type="category" dataKey={spec.x_key} {...AXIS} axisLine={false} width={130} tick={{ fontSize: 11 }} />
        <Tooltip content={<Tip />} cursor={{ fill: "var(--accent-wash)" }} />
        <ReferenceLine x={0} stroke="var(--line-strong)" />
        <Bar dataKey={key} maxBarSize={18} radius={4} isAnimationActive={false}>
          {spec.data.map((row, i) => (
            <Cell key={i} fill={Number(row[key]) < 0 ? "var(--diverge-neg)" : "var(--diverge-pos)"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function WaterfallView({ spec }: { spec: ChartSpec }) {
  // Position each step: totals stand on zero; changes float from the running total.
  let running = 0;
  const rows = spec.data.map((row) => {
    const value = Number(row.value);
    if (row.kind === "total") {
      running = value;
      return { ...row, base: 0, size: value, sign: 0 };
    }
    const start = running;
    running += value;
    return { ...row, base: Math.min(start, running), size: Math.abs(value), sign: Math.sign(value) };
  });
  const Tip = makeTooltip(spec, [["value", "Value"]]);
  return (
    <ResponsiveContainer width="100%" height={HEIGHT}>
      <BarChart data={rows} margin={MARGIN} barCategoryGap="30%">
        <CartesianGrid vertical={false} />
        <XAxis dataKey={spec.x_key} {...AXIS} tick={{ fontSize: 11 }} interval={0} />
        <YAxis {...AXIS} axisLine={false} width={56} tickFormatter={(v: number) => axisTick(v, spec.unit)} />
        <Tooltip content={<Tip />} cursor={{ fill: "var(--accent-wash)" }} />
        <Bar dataKey="base" stackId="w" fill="transparent" isAnimationActive={false} />
        <Bar dataKey="size" stackId="w" maxBarSize={36} radius={[4, 4, 0, 0]} isAnimationActive={false}>
          {rows.map((row, i) => (
            <Cell
              key={i}
              fill={row.sign === 0 ? "var(--line-strong)" : row.sign < 0 ? "var(--diverge-neg)" : "var(--diverge-pos)"}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function ForecastView({ spec }: { spec: ChartSpec }) {
  const rows = spec.data.map((row) => ({
    ...row,
    band95: row.lower_95 != null ? [row.lower_95, row.upper_95] : null,
    band80: row.lower_80 != null ? [row.lower_80, row.upper_80] : null,
  }));
  const Tip = makeTooltip(spec, [
    ["actual", "Actual"],
    ["forecast", "Forecast"],
    ["lower_80", "80% interval, low"],
    ["upper_80", "80% interval, high"],
  ]);
  return (
    <ResponsiveContainer width="100%" height={HEIGHT}>
      <ComposedChart data={rows} margin={MARGIN}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey={spec.x_key} {...AXIS} minTickGap={24} />
        <YAxis {...AXIS} axisLine={false} width={56} tickFormatter={(v: number) => axisTick(v, spec.unit)} />
        <Tooltip content={<Tip />} cursor={{ stroke: "var(--line-strong)" }} />
        <Area dataKey="band95" stroke="none" fill="var(--series-2)" fillOpacity={0.08} isAnimationActive={false} />
        <Area dataKey="band80" stroke="none" fill="var(--series-2)" fillOpacity={0.14} isAnimationActive={false} />
        <Line dataKey="actual" stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line
          dataKey="forecast"
          stroke="var(--series-2)"
          strokeWidth={2}
          dot={{ r: 4, fill: "var(--series-2)", stroke: "var(--surface)", strokeWidth: 2 }}
          isAnimationActive={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function ScatterView({ spec }: { spec: ChartSpec }) {
  return (
    <ResponsiveContainer width="100%" height={HEIGHT}>
      <ComposedChart data={spec.data} margin={MARGIN}>
        <CartesianGrid />
        <XAxis dataKey={spec.x_key} {...AXIS} />
        <YAxis {...AXIS} axisLine={false} width={56} />
        <Scatter dataKey={spec.series[0]!.key} fill="var(--series-1)" isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function Legend({ spec }: { spec: ChartSpec }) {
  if (spec.type === "forecast") {
    return (
      <div className="mt-2 flex flex-wrap gap-4 text-xs text-ink-2">
        <span className="flex items-center gap-1.5"><i className="h-0.5 w-4 bg-[var(--series-1)]" />Actual</span>
        <span className="flex items-center gap-1.5"><i className="h-0.5 w-4 bg-[var(--series-2)]" />Forecast</span>
        <span className="flex items-center gap-1.5"><i className="h-3 w-4 rounded-sm bg-[var(--series-2)] opacity-25" />80% / 95% interval</span>
      </div>
    );
  }
  if (spec.type === "contribution" || spec.type === "waterfall") {
    return (
      <div className="mt-2 flex flex-wrap gap-4 text-xs text-ink-2">
        <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-[var(--diverge-pos)]" />Increase</span>
        <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-[var(--diverge-neg)]" />Decrease</span>
      </div>
    );
  }
  if (spec.series.length >= 2) {
    const colors = ["var(--series-1)", "var(--series-2)"];
    return (
      <div className="mt-2 flex flex-wrap gap-4 text-xs text-ink-2">
        {spec.series.map((s, i) => (
          <span key={s.key} className="flex items-center gap-1.5">
            <i className="h-3 w-3 rounded-full" style={{ background: colors[i % 2] }} />
            {s.label}
          </span>
        ))}
      </div>
    );
  }
  return null;
}

function DataTable({ spec }: { spec: ChartSpec }) {
  const columns = [spec.x_key, ...spec.series.map((s) => s.key)];
  const labels: Record<string, string> = Object.fromEntries(spec.series.map((s) => [s.key, s.label]));
  return (
    <div className="max-h-64 overflow-auto rounded-lg border border-line">
      <table className="w-full text-left text-xs tabular">
        <thead className="sticky top-0 bg-surface-2 text-ink-2">
          <tr>
            {columns.map((c) => (
              <th key={c} className="px-3 py-1.5 font-medium">{labels[c] ?? c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {spec.data.map((row, i) => (
            <tr key={i} className="border-t border-line">
              {columns.map((c) => (
                <td key={c} className="px-3 py-1.5">
                  {typeof row[c] === "number" ? valueText(row[c], spec.unit) : String(row[c] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ChartCard({ spec }: { spec: ChartSpec }) {
  const [table, setTable] = useState(false);
  const View = {
    line: LineView,
    bar: BarView,
    stacked_bar: BarView,
    contribution: ContributionView,
    waterfall: WaterfallView,
    forecast: ForecastView,
    scatter: ScatterView,
  }[spec.type];
  return (
    <figure className="card p-4">
      <figcaption className="mb-3 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-sm font-medium">{spec.title}</p>
          {spec.subtitle ? <p className="text-xs text-ink-2">{spec.subtitle}</p> : null}
        </div>
        <button
          type="button"
          onClick={() => setTable((t) => !t)}
          className="shrink-0 rounded-md p-1.5 text-ink-2 hover:bg-surface-2 hover:text-ink"
          aria-label={table ? "Show chart" : "Show data table"}
          title={table ? "Show chart" : "Show data table"}
        >
          {table ? <BarChart3 className="h-4 w-4" /> : <Table2 className="h-4 w-4" />}
        </button>
      </figcaption>
      {table ? <DataTable spec={spec} /> : <View spec={spec} />}
      {table ? null : <Legend spec={spec} />}
    </figure>
  );
}
