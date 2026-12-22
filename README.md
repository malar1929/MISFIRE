# MISFIRE

**AI-powered instruction testing and failure prediction.** MISFIRE reviews instructions for likely misunderstandings, hidden assumptions, and hypothetical failure paths, then proposes a clearer, numbered rewrite.

> Persona interpretations and failure scenarios are AI-generated simulations, not results from real user testing or confirmed real-world incidents. Review all suggestions before use; the revised instruction is not guaranteed to be complete or error-free.

## Features

- Five cognitive personas: beginner, experienced user, first-time user, fast worker, and detail-oriented user.
- Hidden assumption review covering tools, prerequisites, quantities, terminology, safety, and task boundaries.
- What-if failure predictions with triggers, consequences, severity, and prevention suggestions.
- A sentence-level risk heatmap with corrections.
- A repair lab that marks uncertain details for human confirmation.
- Before/after clarity, ambiguity, missing-information, and execution-risk evaluation.
- One structured Groq request powers the report; Pydantic validates responses and retries once if the result is incomplete or invalid.
- Validated results can be reused within the current Streamlit session; instruction text is not placed in a shared cache.

The app does not generate offline or canned analysis results. A Groq API key is required to run an analysis.

## Requirements

- Python 3.10 or newer
- A Groq API key
- The project virtual environment (`venv`) or another Python environment

## Setup

From the project directory in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Add your Groq key to `.env`:

```dotenv
GROQ_API_KEY=your_real_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

The default model supports JSON-object responses. `GROQ_MODEL` can be changed to another supported Groq model. For compatibility, MISFIRE also reads the earlier misspelled `GROK_API_KEY` variable if `GROQ_API_KEY` is unset. Never commit `.env` or share its contents.

## Launch

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Paste an instruction or load the example text and choose **Analyze with Groq**. The example button only fills the input; all findings are generated live.

## Architecture

```text
Streamlit UI
  -> input validation and sentence preprocessing
  -> one Groq JSON-mode analysis request
  -> Pydantic response validation (one safe retry for malformed output)
  -> persona / assumptions / failures / heatmap / repair / evaluation views
```

`modules/analyzer.py` orchestrates the workflow and combines the focused prompt modules. `utils/groq_client.py` loads and initializes the official Groq Python SDK. `utils/validators.py` defines and validates the analysis schema. API keys and raw provider exceptions are never rendered or logged.

## Verification

Run local unit tests with:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Live analysis requires network access and a valid `GROQ_API_KEY` in `.env`.

## Groq access troubleshooting

- **HTTP 401:** Check that `GROQ_API_KEY` in `.env` is correct and active; MISFIRE never prints the key.
- **HTTP 403:** Check account access and API key permissions in the Groq console.
- **HTTP 429:** Check your Groq rate and token limits, then retry.
- **Network/timeout errors:** Check connectivity and retry. Provider error bodies are not shown in the UI.
