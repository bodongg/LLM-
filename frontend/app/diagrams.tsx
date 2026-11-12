"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { type Analysis, type Layer, type Token, percentage, tokenLabel } from "./api";

const columns = ["Embeddings", "Layer 1", "Layer 2", "Layer N", "Scores"];
const layerNames: Record<Layer, string> = { "1": "Layer 1", "2": "Layer 2", last: "Layer N" };
const nodeRows = [67, 101, 135, 169];
const columnX = (index: number) => 189 + index * 106;

function compactLabel(token: Token, limit: number) {
  const label = Array.from(tokenLabel(token));
  return label.length > limit ? label.slice(0, limit - 1).join("") + "…" : label.join("");
}

export function Transformer({ result, tokens, questionIndices }: {
  result: Analysis | null | undefined;
  tokens: Token[];
  questionIndices: number[];
}) {
  const [selectedQuery, setSelectedQuery] = useState<number | null>(null);
  const [hasInspected, setHasInspected] = useState(false);
  const questionTokens = questionIndices.map((index) => tokens[index]);

  function selectQuery(query: number | null) {
    setHasInspected(true);
    setSelectedQuery(query);
  }

  return (
    <>
      <TransformerDiagram
        tokens={questionTokens}
        selectedToken={selectedQuery === null ? -1 : questionIndices.indexOf(selectedQuery)}
        sweep={!hasInspected}
        onSelect={(index) => selectQuery(questionIndices[index])}
      />
      <p className="annotation mt-2">
        Follow each question token through the layers in this schematic.
        Select a token to inspect its attention.
        {result && " · " + result.layer_count + " model layers"}
        <span className="mobile-diagram-hint"> Swipe to see all columns.</span>
      </p>
      {result && (
        <AttentionGraph
          result={result}
          tokens={tokens}
          questionIndices={questionIndices}
          selectedQuery={selectedQuery}
          onSelect={selectQuery}
        />
      )}
    </>
  );
}

const tokenTraceMs = 1450;
const inputRailTop = 44;
const inputRailHeight = 140;

function traceRoute(index: number, inputY: number) {
  const points = columns.map((_, column) =>
    "L" + columnX(column) + " " + nodeRows[(index + column) % nodeRows.length],
  );
  return "M127 " + inputY + " " + points.join(" ");
}

function keepTokenVisible(button: HTMLElement, list: HTMLUListElement) {
  // Scroll only the token rail, so the animation never moves the page.
  const top = button.offsetTop;
  const bottom = top + button.offsetHeight;
  if (top < list.scrollTop) list.scrollTop = top;
  if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
}

function TransformerDiagram({ tokens, selectedToken, sweep, onSelect }: {
  tokens: Token[];
  selectedToken: number;
  sweep: boolean;
  onSelect: (index: number) => void;
}) {
  const diagramRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const [visible, setVisible] = useState(false);
  const [traceIndex, setTraceIndex] = useState(-1);
  const [inputY, setInputY] = useState(inputRailTop);
  const tracing = sweep && traceIndex >= 0 && traceIndex < tokens.length;
  const activeIndex = sweep ? Math.min(traceIndex, tokens.length - 1) : selectedToken;
  const activeToken = tokens[activeIndex];
  const route = activeToken && traceRoute(activeIndex, inputY);

  useEffect(() => {
    const diagram = diagramRef.current;
    if (!diagram || tokens.length === 0) return;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.intersectionRatio >= 0.5) {
        setVisible(true);
        observer.disconnect();
      }
    }, { threshold: 0.5 });
    observer.observe(diagram);
    return () => observer.disconnect();
  }, [tokens.length]);

  useEffect(() => {
    if (!visible || !sweep || traceIndex >= tokens.length) return;
    const timer = window.setTimeout(
      () => setTraceIndex((index) => index + 1),
      traceIndex < 0 ? 0 : tokenTraceMs,
    );
    return () => window.clearTimeout(timer);
  }, [visible, sweep, traceIndex, tokens.length]);

  function updateInputPosition(list: HTMLUListElement, button: HTMLElement) {
    const center = button.offsetTop - list.scrollTop + button.offsetHeight / 2;
    setInputY(inputRailTop + Math.max(0, Math.min(inputRailHeight, center)));
  }

  useLayoutEffect(() => {
    const list = listRef.current;
    const button = list?.children.item(activeIndex)?.firstElementChild;
    if (list && button instanceof HTMLElement) {
      keepTokenVisible(button, list);
      updateInputPosition(list, button);
    }
  }, [activeIndex]);

  return (
    <div ref={diagramRef} className="network scroll-frame" tabIndex={0} aria-label="Scrollable transformer schematic">
      {tokens.length > 0 && (
        <div className="network-trace-status">
          <span>
            {tracing ? "Tracing token" : sweep && activeToken ? "Trace complete" : activeToken ? "Inspecting token" : "Input token trace"}
            {activeToken && " · " + (activeIndex + 1) + " / " + tokens.length}
          </span>
          {activeToken && <strong>{tokenLabel(activeToken)}</strong>}
        </div>
      )}
      <svg viewBox="0 0 680 238" className="network-svg" role="group" aria-label="Transformer schematic with selectable question tokens">
        <defs>
          <linearGradient id="layer-fill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#393259" />
            <stop offset="100%" stopColor="#191a2c" />
          </linearGradient>
        </defs>
        {columns.map((label, column) => (
          <g key={label}>
            <rect x={columnX(column) - 31} y="46" width="62" height="148" rx="15" fill="url(#layer-fill)" stroke="#635680" strokeOpacity=".5" />
            <text className="layer-caption" x={columnX(column)} y="218" textAnchor="middle">{["ENCODE", "ATTEND", "REFINE", "CONTEXT", "PREDICT"][column]}</text>
          </g>
        ))}
        <text className="network-label" x="21" y="30">Input tokens</text>
        {columns.map((label, column) => (
          <text className="network-label" key={label} x={columnX(column)} y="30" textAnchor="middle">
            {label}
          </text>
        ))}

        {columns.slice(0, -1).map((label, column) => (
          <g key={label}>
            {nodeRows.map((start) =>
              nodeRows.map((end) => (
                <line className="network-link" key={start + ":" + end} x1={columnX(column)} y1={start} x2={columnX(column + 1)} y2={end} />
              )),
            )}
          </g>
        ))}

        {tokens.length ? (
          <>
            <foreignObject x="21" y={inputRailTop} width="106" height={inputRailHeight}>
              <ul
                ref={listRef}
                className="network-input-list scroll-frame"
                aria-label="Transformer input tokens"
                onScroll={(event) => {
                  const list = event.currentTarget;
                  const button = list.children.item(activeIndex)?.firstElementChild;
                  if (button instanceof HTMLElement) updateInputPosition(list, button);
                }}
              >
                {tokens.map((token, index) => (
                  <li key={index}>
                    <button
                      className="network-input-token"
                      type="button"
                      aria-pressed={selectedToken === index}
                      data-traced={activeIndex === index}
                      aria-label={"Inspect question token " + (index + 1) + ": " + tokenLabel(token)}
                      title={tokenLabel(token)}
                      onClick={() => onSelect(index)}
                    >
                      {tokenLabel(token)}
                    </button>
                  </li>
                ))}
              </ul>
            </foreignObject>
          </>
        ) : <text className="network-token" x="21" y="105">Awaiting input</text>}

        {columns.map((label, column) => (
          <g key={label}>
            {nodeRows.map((y) => <circle className="network-node" key={y} cx={columnX(column)} cy={y} r="7" />)}
          </g>
        ))}

        {route && (
          <g key={activeIndex} aria-hidden="true">
            <path className="network-trace-route" d={route} />
            {tracing && (
              <path className="network-trace-pulse" d={route} pathLength="100"
                style={{ animationDuration: tokenTraceMs - 200 + "ms" }} />
            )}
          </g>
        )}
      </svg>
    </div>
  );
}

function AttentionGraph({ result, tokens, questionIndices, selectedQuery, onSelect }: {
  result: Analysis;
  tokens: Token[];
  questionIndices: number[];
  selectedQuery: number | null;
  onSelect: (query: number | null) => void;
}) {
  const [layer, setLayer] = useState<Layer>("last");
  const query = selectedQuery ?? tokens.length - 1;
  const weights = query === tokens.length - 1
    ? result.attention[layer]
    : result.attention_by_query[layer][query];
  const source = tokens[query];
  const questionPositions = new Set(questionIndices);
  const contextIndices = tokens.flatMap((_, index) => questionPositions.has(index) ? [] : [index]);
  const targetOrder = [...questionIndices, ...contextIndices];

  function queryButtons(indices: number[]) {
    return indices.map((index) => (
      <button
        className="query-token"
        type="button"
        key={index}
        aria-label={"Token " + (index + 1) + ": " + tokenLabel(tokens[index])}
        aria-pressed={selectedQuery === index}
        onClick={() => onSelect(index)}
      >
        {tokenLabel(tokens[index])}
      </button>
    ));
  }

  return (
    <div className="attention-panel">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3>Attention map</h3>
          <p className="annotation">Select any question token to see where it attends in this layer.</p>
        </div>
        <div className="layer-picker" role="group" aria-label="Attention layer">
          {(["1", "2", "last"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={layer === option} onClick={() => setLayer(option)}>
              {layerNames[option]}{option === "last" && " · " + result.layer_count}
            </button>
          ))}
        </div>
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5" role="group" aria-label="Question tokens">
        {queryButtons(questionIndices)}
      </div>
      {contextIndices.length > 0 && (
        <details className="model-context">
          <summary>Inspect extra model context · {contextIndices.length} tokens</summary>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Extra context tokens">
            {queryButtons(contextIndices)}
          </div>
        </details>
      )}
      <div className="prediction-query">
        <button className="query-token" type="button" aria-pressed={selectedQuery === null} onClick={() => onSelect(null)}>
          Next-token prediction
        </button>
        <p className="annotation">
          {selectedQuery === null
            ? "The model uses the last position to score the next answer token."
            : "Softmax still uses the last position, independently of the token you inspect here."}
        </p>
      </div>
      <div className="attention-scroll scroll-frame" tabIndex={0} aria-label="Scrollable attention weights">
        <svg
          role="img"
          aria-label={"Attention weights from token " + (query + 1) + " in " + layerNames[layer]}
          viewBox={"0 0 390 " + (weights.length * 24 + 37)}
          className="attention-svg" key={layer + ":" + query}
        >
          <text className="graph-heading" x="13" y="18">FROM</text>
          <text className="graph-heading" x="234" y="18">ATTENDS TO</text>
          <text className="graph-heading" x="377" y="18" textAnchor="end">WEIGHT</text>
          {targetOrder.map((index, row) => {
            const weight = weights[index];
            const y = 40 + row * 24;
            return (
              <g key={index}>
                {weight > 0 && (
                  <path
                    className="attention-arc"
                    d={"M122 40 C172 40 168 " + y + " 222 " + y}
                    strokeWidth={0.65 + 8 * weight}
                    opacity={0.24 + 0.76 * weight}
                  />
                )}
                <circle cx="222" cy={y} r="2.5" fill={weight > 0 ? "#a9a3ff" : "#36364c"} />
                <text className="graph-target" x="234" y={y + 4}>
                  {(index + 1).toString().padStart(2, "0")} {compactLabel(tokens[index], 13)}
                </text>
                <text className="graph-weight" x="377" y={y + 4} textAnchor="end">{percentage(weight)}</text>
                <title>{tokenLabel(tokens[index]) + " · " + percentage(weight)}</title>
              </g>
            );
          })}
          <rect x="12" y="29" width="110" height="22" rx="4" className="graph-source" />
          <text x="19" y="44" className="graph-target">
            {(query + 1).toString().padStart(2, "0")} {compactLabel(source, 12)}
          </text>
        </svg>
      </div>
      <ul className="sr-only" aria-label="Attention weights">
        {weights.map((weight, index) => (
          <li key={index}>{"Token " + (index + 1) + " " + tokenLabel(tokens[index]) + ", " + percentage(weight)}</li>
        ))}
      </ul>
      <p className="annotation">Weights are averaged over heads. Future positions receive zero attention.</p>
    </div>
  );
}
