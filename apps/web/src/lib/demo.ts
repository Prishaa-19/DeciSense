/** True on the hosted public demo (web app on Vercel, API on Render's free tier). */
export const DEMO = process.env.NEXT_PUBLIC_DEMO === "1";

// shortcut: Vercel's free plan rejects request bodies over 4.5 MB; self-hosted, the API allows 50 MB.
export const MAX_UPLOAD_MB = DEMO ? 4 : 50;

export const DEMO_NOTICE =
  "Public demo: your files and analyses are private to this browser and are deleted when the server goes idle " +
  "(about 15 minutes without visitors). Your questions and a summary of your data's structure (never its rows) may " +
  "be sent to an AI model provider. Do not upload confidential data. After a quiet spell, the first request can take " +
  "a minute while the server wakes up.";
