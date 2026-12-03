"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { ArrowRight, Calculator, FileCheck2, MessageSquareText, Scale, Search, Upload } from "lucide-react";
import { api, errorMessage } from "@/lib/api";
import { DEMO, DEMO_NOTICE } from "@/lib/demo";
import { Button, ErrorNote } from "@/components/ui";

const FLOW = [
  { icon: Upload, title: "Upload data", text: "CSV or Excel. Columns are typed and profiled; every change to your data is listed." },
  { icon: MessageSquareText, title: "Ask a question", text: "In plain language: why did revenue fall, what happens next, what should we prioritise." },
  { icon: Search, title: "Agents investigate", text: "A planner chooses analyses; analysts run them through typed tools; a critic checks the result." },
  { icon: Calculator, title: "Evidence", text: "Every number comes from a recorded calculation: tool, inputs, SQL and dataset version." },
  { icon: Scale, title: "Decision", text: "Recommendations cite their findings, state impact, risk and what to monitor." },
];

const PRINCIPLES = [
  ["Numbers are calculated, never generated", "Language models plan and explain. Totals, changes, forecasts and elasticities come from deterministic code."],
  ["Every claim is checked", "Before anything is shown, each number is matched against the calculation it cites. Causal language without a causal method is rejected."],
  ["Facts, inferences and forecasts are labelled", "A forecast is never presented as a fact, and an association is never presented as a cause."],
  ["It says when it cannot answer", "If the data cannot support an answer, you are told what is missing instead of being given a guess."],
];

export default function Home() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Wakes a sleeping demo server while the visitor reads, and sets the visitor cookie before any write.
  useEffect(() => {
    api.health().catch(() => undefined);
  }, []);

  async function tryDemo() {
    setBusy(true);
    setError(null);
    try {
      const dataset = await api.loadSample();
      const session = await api.createSession(dataset.id);
      router.push(`/sessions/${session.id}`);
    } catch (e) {
      setError(errorMessage(e));
      setBusy(false);
    }
  }

  return (
    <div>
      <section className="py-12 sm:py-20">
        <p className="text-sm font-medium text-accent-ink">AI decision intelligence</p>
        <h1 className="mt-3 max-w-3xl text-4xl font-semibold tracking-tight sm:text-5xl">Turn business data into decisions.</h1>
        <p className="mt-5 max-w-2xl text-lg leading-8 text-ink-2">
          DeciSense combines AI agents, statistical analysis, forecasting and evidence to investigate business questions and
          produce explainable recommendations.
        </p>
        <div className="mt-8 flex flex-wrap gap-3">
          <Button onClick={() => void tryDemo()} disabled={busy}>
            {busy ? "Preparing the demo…" : "Try it on sample data"} <ArrowRight className="h-4 w-4" />
          </Button>
          <Link href="/datasets">
            <Button variant="secondary">Upload your own file</Button>
          </Link>
        </div>
        <p className="mt-3 text-xs text-muted">The sample is a synthetic retail dataset (51,000 transactions); it describes no real company.</p>
        {DEMO ? <p className="mt-2 max-w-2xl text-xs text-muted">{DEMO_NOTICE}</p> : null}
        {error ? <div className="mt-4 max-w-xl"><ErrorNote message={error} /></div> : null}
      </section>

      <section aria-label="How DeciSense works" className="grid gap-3 md:grid-cols-5">
        {FLOW.map((step, i) => (
          <div key={step.title} className="card relative p-4">
            <step.icon className="h-5 w-5 text-accent" aria-hidden />
            <p className="mt-3 text-sm font-semibold">
              <span className="tabular mr-1.5 text-muted">{i + 1}</span>
              {step.title}
            </p>
            <p className="mt-1 text-sm leading-6 text-ink-2">{step.text}</p>
          </div>
        ))}
      </section>

      <section className="mt-16 grid gap-8 lg:grid-cols-2">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">Built so you can check the answer</h2>
          <p className="mt-3 leading-7 text-ink-2">
            Ask “Why did revenue decline in Q3?” and DeciSense measures the change, checks it against the same quarter a year
            earlier, attributes it to products, regions and channels, separates price from volume, scans for abnormal weeks,
            and drills into the area where the decline is concentrated. Every recommendation has a <em>Why?</em> that walks
            back to the exact query that produced each number.
          </p>
          <Link href="/architecture" className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-accent-ink hover:underline">
            See how it works <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
        <ul className="grid gap-3 sm:grid-cols-2">
          {PRINCIPLES.map(([title, text]) => (
            <li key={title} className="card p-4">
              <FileCheck2 className="h-4 w-4 text-good" aria-hidden />
              <p className="mt-2 text-sm font-semibold">{title}</p>
              <p className="mt-1 text-sm leading-6 text-ink-2">{text}</p>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
