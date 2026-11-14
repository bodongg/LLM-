"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import {
  analyze, findSource, getHealth, MAX_PROMPT, MAX_TOKENS, MODEL_BACKEND_CONFIGURED, percentage, tokenLabel, visibleText,
  type Analysis, type Candidate, type Health, type SourceLookup, type Token,
} from "./api";
import { Transformer } from "./diagrams";

const examples = ["What is the capital of France?", "When did dinosaurs become extinct?"];
const colors = ["violet", "blue", "mint", "amber", "pink", "cyan"];

type Run = {
  prompt: string;
  history: Candidate[];
  result: Analysis | null;
  prefix: string;
  newest: string;
  useSources: boolean;
  lookup?: SourceLookup;
};

function finished(run: Run | null) {
  return Boolean(run?.result?.answer_complete || run?.result?.is_end || run?.history.length === MAX_TOKENS);
}

function splitResponse(previous: string, current: string) {
  // Some byte tokens complete a Unicode character started by a previous token.
  const before = Array.from(previous);
  const after = Array.from(current);
  let common = 0;
  while (common < before.length && before[common] === after[common]) common++;
  return { prefix: after.slice(0, common).join(""), newest: after.slice(common).join("") };
}

function Stage({ number, title, detail, children }: {
  number: number;
  title: string;
  detail: string;
  children: ReactNode;
}) {
  const section = useRef<HTMLElement>(null);
  const [visible, setVisible] = useState(false);
  const [animation, setAnimation] = useState(0);
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) setVisible(true);
    }, { threshold: 0.12 });
    if (section.current) observer.observe(section.current);
    return () => observer.disconnect();
  }, []);
  return (
    <section ref={section} id={"step-" + number} className={"stage " + (visible ? "is-visible" : "")} aria-labelledby={"stage-" + number}>
      <div className="stage-heading">
        <span className="stage-number">{String(number).padStart(2, "0")}</span>
        <div>
          <h2 id={"stage-" + number}>{title}</h2>
          <p>{detail}</p>
        </div>
      </div>
      <button className="stage-replay" type="button" aria-label={"Replay " + title} onClick={() => setAnimation((value) => value + 1)}>
        <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true"><path d="M4 7a6 6 0 1 1 0 6M4 3v4h4" /></svg> Replay
      </button>
      <div className="stage-content" key={animation}>{children}</div>
    </section>
  );
}

function TokenList({ tokens, ids = false }: { tokens: Token[]; ids?: boolean }) {
  return (
    <ul className="flex flex-wrap gap-2" aria-label={ids ? "Token IDs in context order" : "Tokens in context order"}>
      {tokens.map((token, index) => (
        <li
          key={index}
          style={{ animationDelay: Math.min(index * 65, 650) + "ms" }}
          title={tokenLabel(token) + " · ID " + token.id}
          className={"token-chip " + (ids ? "id-chip " : "") + colors[index % colors.length]}
        >
          <span className="flip-front" aria-hidden="true">{ids ? tokenLabel(token) : token.display}</span>
          <span className="flip-back">{ids ? token.id : tokenLabel(token)}</span>
        </li>
      ))}
    </ul>
  );
}

function QuestionTokens({ question, context, ids = false }: {
  question: Token[];
  context: Token[];
  ids?: boolean;
}) {
  return (
    <>
      {question.length > 0 && <TokenList tokens={question} ids={ids} />}
      {context.length > 0 && (
        <details className="model-context">
          <summary>Extra model context · {context.length} tokens</summary>
          <p className="annotation">Chat formatting and any answer tokens already generated.</p>
          <TokenList tokens={context} ids={ids} />
        </details>
      )}
    </>
  );
}

function ProbabilityBars({ result }: { result: Analysis }) {
  return (
    <>
      <ol className="probabilities">
        {result.top_k.map((token, index) => (
          <li key={token.id} className={index === 0 ? "picked" : undefined}>
            <span className="candidate"><span className="candidate-rank">{String(index + 1).padStart(2, "0")}</span>{tokenLabel(token)} {index === 0 && <small>← picked</small>}</span>
            <div className="prob-track" aria-hidden="true">
              <div style={{ width: token.probability * 100 + "%" }} />
            </div>
            <span className="prob-value">{percentage(token.probability)}</span>
          </li>
        ))}
      </ol>
      <p className="annotation mt-3">Entropy {result.confidence.entropy.toFixed(2)} nats across the vocabulary.</p>
    </>
  );
}

function Confidence({ history }: { history: Candidate[] }) {
  const risky = history.some(({ probability }) => probability < 0.5);
  return (
    <>
      <p className={"risk-label " + (risky ? "low" : "clear")}>
        {risky ? "At least one token fell below 50%" : "Every token is at or above 50%"}
      </p>
      <ul className="flex flex-wrap gap-2">
        {history.map((token, index) => {
          const band = token.probability >= 0.8 ? "high" : token.probability >= 0.5 ? "medium" : "low";
          return (
            <li className={"confidence-chip " + band} key={index}>
              <span className="sr-only">{"Token " + (index + 1) + " "}</span>
              {tokenLabel(token)} <span>{percentage(token.probability)}</span>
            </li>
          );
        })}
      </ul>
      <div className="confidence-legend"><span>● High · 80%+</span><span>● Medium · 50–79%</span><span>● Low · below 50%</span></div>
      <p className="annotation mt-3">Confidence measures how likely the model found each token. Factual accuracy requires a separate check.</p>
    </>
  );
}

export default function Home() {
  const [prompt, setPrompt] = useState("");
  const promptLength = Array.from(prompt).length;
  const promptTooLong = promptLength > MAX_PROMPT;
  const [health, setHealth] = useState<Health | "offline" | null>(null);
  const [run, setRun] = useState<Run | null>(null);
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [autoplay, setAutoplay] = useState(false);
  const [replay, setReplay] = useState(0);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!MODEL_BACKEND_CONFIGURED) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function check() {
      try {
        const nextHealth = await getHealth(controller.signal);
        if (!controller.signal.aborted) setHealth(nextHealth);
      } catch {
        if (!controller.signal.aborted) setHealth("offline");
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(check, 2500);
      }
    }
    void check();
    return () => {
      controller.abort();
      request.current?.abort();
      clearTimeout(timer);
    };
  }, []);

  const advance = useCallback(async (current: Run) => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setError("");
    try {
      let lookup = current.lookup;
      if (current.useSources && !lookup) {
        setPending("Checking sources…");
        lookup = await findSource(current.prompt, controller.signal);
        if (controller.signal.aborted) return;
      }
      setPending("Analyzing token " + (current.history.length + 1) + "…");
      const result = await analyze(
        current.prompt,
        current.history.map((token) => token.text),
        controller.signal,
        (message) => { if (!controller.signal.aborted) setPending(message); },
        lookup?.id,
      );
      if (controller.signal.aborted) return;
      if (current.result && current.result.model !== result.model) {
        throw new Error("The backend switched models. Restart to begin a fresh trace.");
      }
      const history = [...current.history, result.picked];
      setRun({
        ...current,
        lookup,
        history,
        result,
        ...splitResponse(current.result?.response_text ?? "", result.response_text),
      });
      if (result.answer_complete || result.is_end || history.length === MAX_TOKENS) setAutoplay(false);
      if ((result.answer_complete || result.is_end) && result.response_text.trim()) {
        setPrompt((draft) => draft === current.prompt ? "" : draft);
      }
    } catch (problem) {
      if (controller.signal.aborted) return;
      setAutoplay(false);
      setError(problem instanceof Error ? problem.message : "The model request failed.");
    } finally {
      if (request.current === controller && !controller.signal.aborted) {
        request.current = null;
        setPending("");
      }
    }
  }, []);

  const backendModel = health && health !== "offline" ? health.model : "";
  const backendReady = Boolean(health && health !== "offline" && health.status === "ready");
  const useSources = Boolean(health && health !== "offline" && health.supports_sources);
  const modelChanged = Boolean(run?.result && backendModel && run.result.model !== backendModel);

  useEffect(() => {
    if (!autoplay || pending || !run || finished(run) || modelChanged) return;
    const timer = setTimeout(() => void advance(run), 3000);
    return () => clearTimeout(timer);
  }, [advance, autoplay, modelChanged, pending, run]);

  function start(question: string, lookup?: SourceLookup) {
    if (!question.trim()) return;
    const initial = {
      prompt: question,
      history: [],
      result: null,
      prefix: "",
      newest: "",
      useSources,
      lookup: useSources ? lookup : undefined,
    };
    setRun(initial);
    setAutoplay(true);
    void advance(initial);
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (backendReady && !promptTooLong && !pending) start(prompt);
  }

  const result = run?.result;
  const tokens = result ? [...result.prompt_tokens, ...result.generated_tokens] : [];
  const questionIndices = result?.question_token_indices ?? result?.prompt_tokens.map((_, index) => index) ?? [];
  const questionPositions = new Set(questionIndices);
  const questionTokens = questionIndices.map((index) => tokens[index]);
  const contextTokens = tokens.filter((_, index) => !questionPositions.has(index));
  const count = run?.history.length ?? 0;
  const done = finished(run);
  const unfinishedAtLimit = count === MAX_TOKENS && !result?.answer_complete && !result?.is_end;
  const status = !MODEL_BACKEND_CONFIGURED ? "unconfigured" : health === "offline" ? "offline" : health?.status ?? "checking";
  const statusLabel = {
    checking: "Checking backend", offline: "Backend offline", loading: "Model loading",
    error: "Model unavailable", ready: backendModel,
    unconfigured: "Backend setup required",
  }[status];
  const traceError = modelChanged ? "The backend switched models. Restart to begin a fresh trace." : error;

  return (
    <>
      <header className="masthead">
        <div className="shell masthead-inner">
          <a className="brand" href="/">
            <img src="/icon.svg" width="34" height="34" alt="" />
            LLM Visualizer
          </a>
          <p className={"backend-status " + status}>{statusLabel}</p>
        </div>
      </header>

      <main className="shell">
        <div className="intro">
          <div className="intro-copy">
            <h1>How does a model pick the next token?</h1>
            <p>Ask a question and watch a real language model build its answer one token at a time.</p>
          </div>
          <div className="intro-figure" aria-hidden="true">
            <svg viewBox="0 0 360 184" fill="none">
              <g className="intro-wires">
                <path d="M67 45h31l42 47h97M67 92h73M67 139h31l42-47M201 92l36-47h39M201 92h75M201 92l36 47h39"/>
              </g>
              <path className="intro-signal" d="M67 45h31l42 47h136" pathLength="1"/>
              <g className="intro-tokens">
                <rect x="27" y="31" width="40" height="28" rx="4"/>
                <rect x="27" y="78" width="40" height="28" rx="4"/>
                <rect x="27" y="125" width="40" height="28" rx="4"/>
                <rect x="276" y="31" width="52" height="28" rx="4"/>
                <rect x="276" y="125" width="52" height="28" rx="4"/>
              </g>
              <rect className="intro-picked" x="276" y="78" width="52" height="28" rx="4"/>
              <path className="intro-wires" d="M38 45h18M38 92h18M38 139h18M288 45h28M288 139h28"/>
              <path className="intro-check" d="m296 92 4 4 8-8"/>
              <circle className="intro-junction" cx="140" cy="92" r="4"/>
              <circle className="intro-junction" cx="201" cy="92" r="4"/>
            </svg>
          </div>
        </div>

        <form onSubmit={submit} className="prompt-panel">
          <div className="prompt-heading">
            <label htmlFor="prompt">Your question</label>
            <span className="prompt-count" id="prompt-count">{promptLength} / {MAX_PROMPT}</span>
          </div>
          <div className="prompt-row">
            <textarea
              id="prompt"
              rows={2}
              autoComplete="off"
              disabled={status === "checking"}
              aria-describedby={promptTooLong ? "prompt-count prompt-limit" : "prompt-count"}
              aria-invalid={promptTooLong}
              value={prompt}
              placeholder="What would you like to ask?"
              onChange={(event) => setPrompt(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <button type="submit" className="run-button" disabled={!backendReady || !prompt.trim() || promptTooLong || Boolean(pending)}>
              Run
            </button>
          </div>
          {!backendReady && <p className="annotation mt-2" role="status">
            {status === "unconfigured" ? "Set MODEL_API_URL to the hosted model API in Vercel, then redeploy." : statusLabel}
          </p>}
          <noscript><p className="annotation mt-2">Enable JavaScript to enter a question and run the visualizer.</p></noscript>
          {useSources && <p className="annotation mt-2">Run sends your question to online services to find supporting sources.</p>}
          {promptTooLong && <p id="prompt-limit" className="message error-message">Shorten your question to {MAX_PROMPT} characters to run it.</p>}
          <div className="examples">
            <span>Try an example</span>
            {examples.map((question) => (
              <button type="button" key={question} onClick={() => setPrompt(question)}>{question}</button>
            ))}
          </div>
        </form>

        <div className="trace-bar">
          <div className="trace-label">
            <h2>Generation trace</h2>
            <span className="trace-count">{String(count).padStart(2, "0")} / {MAX_TOKENS}</span>
          </div>
          <div className="controls" aria-label="Generation controls" role="group">
            <button type="button" className="next-button" disabled={!result || done || modelChanged || Boolean(pending) || autoplay} onClick={() => run && void advance(run)}>
              Next token
            </button>
            <button type="button" disabled={!result || done || modelChanged} onClick={() => setAutoplay(!autoplay)}>
              {autoplay ? "Pause autoplay" : "Autoplay"}
            </button>
            <button type="button" disabled={!result || Boolean(pending)} onClick={() => { setAutoplay(false); setReplay((value) => value + 1); }}>Replay animation</button>
            <button type="button" disabled={!run || !backendReady} onClick={() => run && start(run.prompt, run.lookup)}>Restart</button>
          </div>
        </div>
        {pending && <p role="status" className="message loading-message"><span className="spinner" />{pending}</p>}
        {traceError && <p role="alert" className="message error-message">{traceError}</p>}

        <nav className="pipeline-nav" aria-label="Explore the model pipeline">
          {["Tokenize", "Encode", "Transform", "Predict", "Check", "Decode", "Answer"].map((label, index) => (
            <a key={label} href={"#step-" + (index + 1)}><span>{String(index + 1).padStart(2, "0")}</span>{label}</a>
          ))}
        </nav>
        <div className="stages" key={(run?.prompt ?? "") + ":" + replay}>
          <Stage number={1} title="Tokenizer" detail="Split your question into tokens. A token can be a word, a word piece, or punctuation.">
            {tokens.length ? (
              <>
                <p className="input-ribbon"><span>Input</span><strong>{run?.prompt}</strong></p>
                <QuestionTokens question={questionTokens} context={contextTokens} />
                <p className="annotation mt-3">{questionTokens.length} question tokens · ␠ marks a space</p>
              </>
            ) : <p className="empty">Run a question to see how the model splits it.</p>}
          </Stage>
          <Stage number={2} title="Token IDs" detail="Look up the vocabulary ID of each question token in the same order.">
            {tokens.length ? <QuestionTokens question={questionTokens} context={contextTokens} ids /> : <p className="empty">Each piece gets one ID.</p>}
          </Stage>
          <Stage number={3} title="Transformer" detail="Process every question token in the full model context.">
            <Transformer key={result?.model ?? "empty"} result={result} tokens={tokens} questionIndices={questionIndices} />
          </Stage>
          <Stage number={4} title="Softmax" detail="Turn the model’s scores into probabilities and pick the most likely next answer token.">
            {result ? <ProbabilityBars key={count} result={result} /> : <p className="empty">The four most likely candidates will appear here.</p>}
          </Stage>
          <Stage number={5} title="Token confidence" detail="See which tokens the model picked with less than 50% probability.">
            {run?.history.length ? <Confidence history={run.history} /> : <p className="empty">Token confidence appears as the answer grows.</p>}
          </Stage>
          <Stage number={6} title="Detokenizer" detail="Decode the ID picked in Softmax into text and append it to the answer.">
            {result ? (
              <p className="decode" key={count}>
                <span>ID {result.picked.id}</span>
                <span aria-hidden="true">→</span>
                <span>{result.is_end ? "'<end>'" : "'" + tokenLabel(result.picked) + "'"}</span>
              </p>
            ) : <p className="empty">The picked ID and its decoded text will appear here.</p>}
          </Stage>
          <Stage number={7} title="Answer" detail="One short answer, revealed token by token.">
            {run?.result ? (
              <div className="response-panel">
                {unfinishedAtLimit ? (
                  <p role="status">The model reached {MAX_TOKENS} tokens before finishing a sentence.</p>
                ) : (
                  <>
                    <p className="response-text" aria-live="polite">
                      {run.prefix}
                      {run.newest && <mark key={count} data-whitespace={!run.newest.trim() ? visibleText(run.newest) : undefined}>{run.newest}</mark>}
                    </p>
                    <p className="annotation mt-3">
                      {done ? "Answer complete." : "Ready for the next token."}
                    </p>
                  </>
                )}
                {run.result.reference && (
                  <p className="annotation mt-2 flex flex-wrap gap-x-3 gap-y-1">
                    <span>Sources</span>
                    {[run.result.reference, ...(run.result.reference.related ?? [])].map((source) => (
                      <a key={source.url} className="underline underline-offset-4" href={source.url} target="_blank" rel="noreferrer">
                        {source.title}
                      </a>
                    ))}
                  </p>
                )}
              </div>
            ) : <p className="empty">Run your question to see the answer here.</p>}
          </Stage>
        </div>

        <footer>Append each new token and repeat until the answer is complete or reaches the token limit.</footer>
      </main>
    </>
  );
}
