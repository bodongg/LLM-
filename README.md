<p align="center">
  <img src="frontend/app/icon.svg" width="64" height="64" alt="">
</p>

<h1 align="center">LLM Visualizer</h1>

<p align="center">Ask a question. Watch a local language model build its answer, one token at a time.</p>

<p align="center">
  <a href="#run-locally">Run locally</a> ·
  <a href="#source-backed-answers">Source-backed answers</a> ·
  <a href="#api-and-tests">API and tests</a>
</p>

## What you can explore

| Step | What you see |
| --- | --- |
| 01 · Tokenize | The question flips into the model’s tokens, which can be words, word pieces, or punctuation. |
| 02 · Encode | Each token’s vocabulary ID appears in the same order and color. |
| 03 · Transform | The diagram highlights each question token in turn. Select a token and layer to inspect the model’s measured attention. |
| 04 · Predict | Softmax shows the four most likely next tokens and highlights the model’s pick. |
| 05 · Check | The trace shows how likely the model considered each chosen token. |
| 06 · Decode | The selected vocabulary ID turns back into text. |
| 07 · Answer | The answer appears one token at a time. Use **Next token** to inspect a step or **Autoplay** to watch it complete. |

Probabilities and attention weights come from a real PyTorch forward pass on your CPU. The network diagram is a schematic. Token confidence measures likelihood, while factual accuracy depends on the evidence.

## Run locally

**You’ll need** Python 3.11+, Node.js 20.9+, and internet access for dependency installation, the first model download, and source lookup.

Start both terminals in the repository root. These commands select **Qwen 2.5 0.5B Instruct** for question answering. The backend defaults to GPT-2 when `MODEL_NAME` is unset, which is useful for exploring text continuation.

### 1. Start the FastAPI backend

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
$env:MODEL_NAME = 'Qwen/Qwen2.5-0.5B-Instruct'
$env:HF_HOME = Join-Path (Get-Location) '.hf-cache'
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --port 8000
```

**macOS or Linux**

```bash
python3 -m venv .venv
# Linux only: install the CPU wheel before the other requirements.
if [ "$(uname -s)" = Linux ]; then
  .venv/bin/python -m pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r backend/requirements.txt
MODEL_NAME='Qwen/Qwen2.5-0.5B-Instruct' HF_HOME="$PWD/.hf-cache" \
  .venv/bin/python -m uvicorn main:app --app-dir backend --port 8000
```

The first launch downloads the weights from Hugging Face. Check [the backend health endpoint](http://127.0.0.1:8000/health) for `"status": "ready"`.

### 2. Start the Next.js frontend

```sh
cd frontend
npm ci
npm run dev
```

In PowerShell, use `npm.cmd` if script execution blocks `npm`. Open [localhost:3000](http://localhost:3000), enter **What is the capital of France?**, and click **Run**.

<details>
<summary>Production preview and backend URL settings</summary>

Keep FastAPI running and stop the frontend dev server before starting the production preview. Run these commands from `frontend`.

```sh
npm run build
npm run start -- --hostname 127.0.0.1
```

Next.js forwards model requests to `http://127.0.0.1:8000` by default. Set `MODEL_API_URL` before building or starting the dev server to change the proxy target. Set `NEXT_PUBLIC_API_URL` if browsers need to call a separate backend directly, and allow the frontend origin in the backend’s CORS configuration.

</details>

## Deploy on Vercel

Vercel serves the Next.js frontend. The FastAPI backend runs separately and needs enough memory to load Qwen. If the page says **Backend setup required**, the frontend needs the backend's public URL.

1. Deploy the container from `backend/Dockerfile` using `backend/` as its build context. It serves HTTP on port `7860` by default and honors the host's `PORT` variable. Start with one instance and one worker because source lookup IDs are stored in memory.
2. Open `/health` on the backend's public HTTPS URL and wait for `"status": "ready"`.
3. In Vercel, use `frontend` as the project root. Set `MODEL_API_URL` in the Production environment to the backend's base URL, without `/health`. Leave `NEXT_PUBLIC_API_URL` unset to route requests through Vercel.
4. Redeploy the Vercel project. Open `/api/model/health` on the Vercel site and confirm it also reports `"status": "ready"`. Then run an example question.

To run the container on a host you control, use these commands from the repository root and serve it through HTTPS.

```sh
docker build -t llm-visualizer-api backend
docker run --rm -p 7860:7860 llm-visualizer-api
```

Wikipedia lookup works without an API key. If you enable Brave Search, set the key in the backend host's secret settings.

## Source-backed answers

With Qwen, **Run** uses retrieval-augmented generation (RAG). The backend finds a relevant passage, adds it to the model’s context, and links to the reference in the Answer panel. The search uses English Wikipedia for most questions and the official Nobel Prize API for winner questions with a supported category and year. If no passage supports the question, the app says so and leaves the question available for editing.

The default setup needs no search API key. Brave Search is an optional fallback after a Wikipedia miss. To use it, set `BRAVE_SEARCH_API_KEY` in the backend terminal before starting Uvicorn. Keep the key on the backend and leave paid usage disabled for a free-only setup.

## API and tests

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check whether the model is ready. |
| `POST /sources` | Send a `prompt` to find evidence and get a lookup ID. |
| `POST /analyze` | Send a `prompt` and the `generated` tokens to inspect one generation step. |

With the backend ready, inspect the first step directly.

```powershell
'{"prompt":"What is the capital of France?","generated":[]}' |
  curl.exe -fsS -H "Content-Type: application/json" --data-binary "@-" http://127.0.0.1:8000/analyze
```

```bash
curl -fsS http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What is the capital of France?","generated":[]}'
```

<details>
<summary>How to replay a trace through the API</summary>

- Append each exact `picked.text` to `generated` to preserve the model’s vocabulary boundaries. Use `display` for individual token labels and `response_text` for the decoded continuation.
- To ground an answer, call `POST /sources` with the question first and send its returned `id` as `lookup_id` with every `/analyze` request. The ID is tied to the same question and expires after 30 minutes.
- The API accepts up to 500 characters and 256 prompt tokens, including chat formatting. Stop at the end token or after 25 generated tokens. To follow the web interface’s short-answer behavior, send `single_sentence: true` on each step and also stop when `answer_complete` is true.
- `attention` contains the final query position’s weights for layers `1`, `2`, and `last`. `attention_by_query` includes earlier positions, so you can inspect what each token attended to.

</details>

Run the backend tests from the project root with the same model and cache settings as the backend. They can reuse the downloaded weights.

```powershell
.\.venv\Scripts\python.exe -m pytest backend -q
```

```bash
.venv/bin/python -m pytest backend -q
```

From `frontend`, run `npm run build` to type-check and build the production UI.

## Project layout

| Path | Stack and role |
| --- | --- |
| [`frontend/`](frontend/) | Next.js App Router, TypeScript, Tailwind CSS, and SVG for the interactive trace. |
| [`backend/`](backend/) | FastAPI, Hugging Face Transformers, and CPU PyTorch for source lookup and model inference. |
