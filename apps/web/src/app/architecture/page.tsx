import type { Metadata } from "next";
import { PageHeader, Section } from "@/components/ui";

export const metadata: Metadata = { title: "How it works · DeciSense" };

const AGENTS = [
  ["Planner", "Reads the question against the dataset: which metrics and filters it names, which periods (resolved by code against the data's own dates), what kind of question it is, and what it asks about that the data cannot show. Produces a typed plan; every step is validated against the tool schemas and the dataset before anything runs."],
  ["Data analyst", "Runs KPIs, comparisons, trends, decompositions, anomaly scans, rankings and segmentation through the tool layer. Turns each result into evidence and findings."],
  ["ML analyst", "Runs forecasting (with backtested model selection), price elasticity and regression. Its findings are labelled as estimates or forecasts, never facts."],
  ["Critic", "Removes any statement whose numbers do not match its evidence, that asserts a cause, or that mislabels a forecast. Repairs incomplete plans and asks for drill-downs. The loop is bounded."],
  ["Decision", "Turns validated findings into recommendations with expected impact, risk and what to monitor, and computes confidence from explicit factors."],
];

const LAYERS = [
  ["Web app", "Next.js. Talks only to its own server, which proxies to the API; no credential reaches the browser."],
  ["API", "FastAPI, typed request and response models, versioned under /api/v1. No analysis logic."],
  ["Orchestration", "LangGraph over a typed state: plan → analysts → synthesis → critic ⟲ → decision. Progress is saved after every step."],
  ["Tools (MCP)", "Thirteen analytics tools served by an MCP server, one instance per session, scoped to that session's dataset."],
  ["Analytics", "Deterministic Python: DuckDB SQL, NumPy, statsmodels. Each call runs on a sandboxed in-memory database holding one dataset."],
  ["Storage", "Uploaded file and typed Parquet in an object store; metadata in PostgreSQL (SQLite locally)."],
];

export default function ArchitecturePage() {
  return (
    <div className="max-w-4xl">
      <PageHeader
        title="How DeciSense works"
        subtitle="AI proposes and orchestrates the analysis. Deterministic systems calculate the facts."
      />

      <figure className="card overflow-x-auto p-5">
        <pre className="font-mono text-[12px] leading-5 text-ink-2">{`question
   │
   ▼
Planner ──► plan (validated against tools + dataset)
   │
   ▼
Data analyst / ML analyst ──► ToolClient ──MCP──► analytics tools ──► DuckDB (one dataset, sandboxed)
   │                                                     │
   │◄──────────── evidence: values + tool, inputs, SQL, dataset hash
   ▼
Findings (rendered by code)  ──►  Critic ──(missing evidence?)──► back to analysts, bounded
                                     │
                                     ▼
                                 Decision ──► answer · recommendations · confidence · charts`}</pre>
        <figcaption className="mt-3 text-xs text-muted">
          With no LLM configured every step runs on its rule-based implementation. With one configured, the planner, critic
          and decision agent can use it, and everything it writes passes the same checks.
        </figcaption>
      </figure>

      <Section title="Agents">
        <dl className="card divide-y divide-line">
          {AGENTS.map(([name, text]) => (
            <div key={name} className="grid gap-1 px-4 py-3 sm:grid-cols-[140px_1fr]">
              <dt className="text-sm font-medium">{name}</dt>
              <dd className="text-sm leading-6 text-ink-2">{text}</dd>
            </div>
          ))}
        </dl>
      </Section>

      <Section title="How a number reaches you">
        <ol className="card list-decimal space-y-2 py-4 pr-4 pl-9 text-sm leading-6 text-ink-2">
          <li>A tool computes it with SQL on the dataset and returns it with its provenance: tool version, inputs, the SQL run and the dataset&apos;s content hash.</li>
          <li>The value becomes part of an evidence object. A finding states it, formatted by code, and cites that evidence.</li>
          <li>Before display, every number in every sentence is matched against the cited evidence at the precision written. “482.9K” must be within 50 of a calculated value.</li>
          <li>Text written by a language model is held to the numbers it was shown; anything else is discarded and the rule-generated text is used instead.</li>
          <li>A recommendation&apos;s impact figure is scenario arithmetic with its formula and inputs recorded, labelled as such.</li>
        </ol>
      </Section>

      <Section title="Layers">
        <dl className="card divide-y divide-line">
          {LAYERS.map(([name, text]) => (
            <div key={name} className="grid gap-1 px-4 py-3 sm:grid-cols-[140px_1fr]">
              <dt className="text-sm font-medium">{name}</dt>
              <dd className="text-sm leading-6 text-ink-2">{text}</dd>
            </div>
          ))}
        </dl>
      </Section>
    </div>
  );
}
