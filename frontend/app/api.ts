export const MAX_PROMPT = 500;
export const MAX_TOKENS = 25;
const API = (process.env.NEXT_PUBLIC_API_URL || "/api/model").replace(/\/$/, "");
export const MODEL_BACKEND_CONFIGURED = process.env.NEXT_PUBLIC_MODEL_BACKEND_CONFIGURED !== "false";

export type Layer = "1" | "2" | "last";

export type Token = { text: string; id: number; display: string };
export type Candidate = Token & { probability: number };
export type SourceLookup = { id: string };
type ReferenceLink = { title: string; url: string };

export type Analysis = {
  model: string;
  reference?: (ReferenceLink & { related?: ReferenceLink[] }) | null;
  layer_count: number;
  prompt_tokens: Token[];
  question_token_indices?: number[];
  generated_tokens: Token[];
  attention: Record<Layer, number[]>;
  attention_by_query: Record<Layer, number[][]>;
  top_k: Candidate[];
  picked: Candidate;
  confidence: { top_probability: number; entropy: number; low_confidence: boolean };
  is_end: boolean;
  answer_complete: boolean;
  response_text: string;
};

export type Health = { status: "ready" | "loading" | "error"; model: string; supports_sources?: boolean };

export async function getHealth(signal: AbortSignal): Promise<Health> {
  const response = await fetch(API + "/health", { signal, cache: "no-store" });
  if (!response.ok) throw new Error("Health check failed.");
  return response.json();
}

export async function findSource(prompt: string, signal: AbortSignal): Promise<SourceLookup> {
  const response = await fetch(API + "/sources", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
    signal,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(typeof data?.detail === "string" ? data.detail : "Source lookup could not be completed.");
  }
  return data;
}

export async function analyze(
  prompt: string,
  generated: string[],
  signal: AbortSignal,
  onLoading: (message: string) => void,
  lookupId?: string,
): Promise<Analysis> {
  // Keep the user's Run request pending while the model finishes loading.
  while (!signal.aborted) {
    let response: Response;
    try {
      response = await fetch(API + "/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, generated, single_sentence: true, lookup_id: lookupId }),
        signal,
      });
    } catch {
      throw new Error("Cannot reach the model. Try again once the model is running.");
    }

    if (response.ok) return response.json();

    const detail = (await response.json().catch(() => null))?.detail;
    if (response.status === 503 && detail?.code === "loading") {
      onLoading(detail.message);
      await new Promise((resolve) => setTimeout(resolve, 1300));
      continue;
    }
    const message = typeof detail === "string" ? detail : detail?.message ?? detail?.[0]?.msg;
    throw new Error(message || "The model could not analyze this step. Check the backend terminal.");
  }
  throw new Error("Request canceled.");
}

export function visibleText(text: string) {
  return text.replaceAll(" ", "␠").replaceAll("\n", "↵").replaceAll("\r", "␍").replaceAll("\t", "⇥");
}

export function tokenLabel(token: Token) {
  // An isolated byte token may only decode once its neighbors have been emitted.
  return token.display.includes("�") ? token.text : visibleText(token.display) || token.text;
}

const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 });

export function percentage(value: number) {
  return value > 0 && value < 0.00005 ? "<0.01%" : percent.format(value);
}
