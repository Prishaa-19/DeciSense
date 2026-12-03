/**
 * Same-origin proxy to the DeciSense API.
 *
 * The browser only ever talks to this app. The API's address and, if one is
 * configured, its key live in server-side environment variables and are added
 * here, so no credential is shipped to the client and no CORS setup is needed.
 */
import { NextResponse, type NextRequest } from "next/server";

const API_URL = (process.env.DECISENSE_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
const API_KEY = process.env.DECISENSE_API_KEY ?? "";
const FORWARDED_REQUEST_HEADERS = ["content-type", "accept", "x-request-id"];
const FORWARDED_RESPONSE_HEADERS = ["content-type", "x-request-id"];
const VISITOR_COOKIE = "decisense_visitor";
const VISITOR_ID = /^[A-Za-z0-9-]{8,64}$/;

async function forward(request: NextRequest, path: string[]): Promise<Response> {
  const target = `${API_URL}/api/v1/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`;
  const headers = new Headers();
  for (const name of FORWARDED_REQUEST_HEADERS) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  if (API_KEY) headers.set("x-api-key", API_KEY);

  // An anonymous id per browser: with an API key set, the API gives each one a private workspace.
  const known = request.cookies.get(VISITOR_COOKIE)?.value;
  const visitor = known && VISITOR_ID.test(known) ? known : crypto.randomUUID();
  headers.set("x-decisense-visitor", visitor);
  // The browser's address, for the API's rate limits. Vercel overwrites x-forwarded-for, so a
  // client cannot choose it there; behind another proxy, make sure that proxy does the same.
  const client = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  if (client) headers.set("x-decisense-client-ip", client);

  const hasBody = !["GET", "HEAD"].includes(request.method);
  let upstream: Response;
  try {
    upstream = await fetch(target, {
      method: request.method,
      headers,
      body: hasBody ? await request.arrayBuffer() : undefined,
      cache: "no-store",
    });
  } catch {
    return Response.json(
      {
        error: {
          code: "api_unreachable",
          message: "The DeciSense API is not reachable. Is it running?",
          details: {},
          request_id: null,
        },
      },
      { status: 502 },
    );
  }

  const responseHeaders = new Headers();
  for (const name of FORWARDED_RESPONSE_HEADERS) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }
  const response = new NextResponse(upstream.status === 204 ? null : await upstream.arrayBuffer(), {
    status: upstream.status,
    headers: responseHeaders,
  });
  if (visitor !== known) {
    // Secure only when served over HTTPS: a Secure cookie is never sent back over plain HTTP.
    const https = request.nextUrl.protocol === "https:" || request.headers.get("x-forwarded-proto") === "https";
    response.cookies.set(VISITOR_COOKIE, visitor, {
      httpOnly: true,
      sameSite: "lax",
      secure: https,
      path: "/",
      maxAge: 60 * 60 * 24 * 30,
    });
  }
  return response;
}

type Context = { params: Promise<{ path: string[] }> };

export async function GET(request: NextRequest, context: Context) {
  return forward(request, (await context.params).path);
}
export async function POST(request: NextRequest, context: Context) {
  return forward(request, (await context.params).path);
}
export async function DELETE(request: NextRequest, context: Context) {
  return forward(request, (await context.params).path);
}

export const dynamic = "force-dynamic";
