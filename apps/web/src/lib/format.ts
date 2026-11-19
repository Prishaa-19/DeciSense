/** Display formatting. Numbers are shown, never computed: they all come from the API. */

export function compact(value: number): string {
  const magnitude = Math.abs(value);
  if (magnitude >= 1e9) return `${(value / 1e9).toFixed(2)}B`;
  if (magnitude >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
  if (magnitude >= 1e4) return `${(value / 1e3).toFixed(1)}K`;
  if (magnitude >= 100) return value.toLocaleString("en-US", { maximumFractionDigits: 0 });
  return value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

export function axisTick(value: number, unit: string): string {
  if (unit === "share") return `${Math.round(value * 100)}%`;
  if (unit === "percent") return `${value}%`;
  const magnitude = Math.abs(value);
  if (magnitude >= 1e6) return `${(value / 1e6).toLocaleString("en-US", { maximumFractionDigits: 1 })}M`;
  if (magnitude >= 1e4) return `${(value / 1e3).toLocaleString("en-US", { maximumFractionDigits: 0 })}K`;
  return value.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export function valueText(value: unknown, unit: string): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  if (unit === "share") return `${(value * 100).toFixed(1)}%`;
  if (unit === "percent") return `${value.toFixed(1)}%`;
  if (unit === "count") return value.toLocaleString("en-US", { maximumFractionDigits: 0 });
  return compact(value);
}

export function bytes(size: number): string {
  if (size >= 1024 * 1024) return `${(size / 1024 / 1024).toFixed(1)} MB`;
  if (size >= 1024) return `${Math.round(size / 1024)} KB`;
  return `${size} B`;
}

export function when(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function day(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, { dateStyle: "medium" });
}

export function seconds(ms: number | null | undefined): string {
  if (ms == null) return "";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export function humanize(name: string): string {
  return name.replace(/_/g, " ");
}
