# Company Policy Q&A Assistant

A Retrieval-Augmented Generation (RAG) application that answers employee questions using internal company policy documents. It retrieves relevant policy sections, generates grounded answers with Google's Gemini API, and returns citations containing the source document, section, and exact supporting quotation.

When supplied policies do not contain enough information, the assistant refuses to guess and returns an unanswered response.

## Features

- Loads company policy documents written in Markdown.
- Splits documents into numbered sections for structured retrieval.
- Generates text embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Retrieves relevant policy sections using cosine similarity.
- Uses Google's Gemini API to generate answers grounded in retrieved content.
- Validates citations against retrieved policy sections and their exact text.
- Refuses to answer questions when available policies lack sufficient information.
- Exposes a REST API built with FastAPI.
- Includes automated tests and an evaluation script for supplied test questions.

## Architecture

The application follows an eight-stage RAG pipeline:

1. **Document Ingestion:** Loads company Markdown policy documents.
2. **Chunking:** Splits each document into numbered sections while preserving document and section metadata.
3. **Embedding Generation:** Converts each section into a numerical vector using `all-MiniLM-L6-v2`.
4. **Retrieval:** Embeds the user's question and retrieves the top 10 most relevant policy sections via cosine similarity.
5. **Retrieval Filtering:** Checks whether the highest-scoring retrieved section meets a minimum similarity threshold of 0.40 before answer generation.
6. **Answer Generation:** Sends the question and retrieved policy sections to Gemini to produce a structured answer with citations.
7. **Citation Validation:** Verifies that each citation references a retrieved document section and matches the source quotation.
8. **Response:** Returns the answer and citations, or refuses to answer when supporting evidence is insufficient.

### RAG Workflow

```text
Policy Documents (Markdown)
          |
          v
   Document Ingestion
          |
          v
    Section Chunking
          |
          v
   Embedding Generation
          |
          v
 In-memory Embedding Matrix
          |
User Question --> Question Embedding
                         |
                         v
                  Similarity Search
                         |
                         v
                 Retrieval Filtering
                         |
                         v
                  Gemini Generation
                         |
                         v
                 Citation Validation
                         |
                         v
                  API Response
```

## Models Used

| Role | Model | Where it runs |
| --- | --- | --- |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional) | Locally, downloaded from Hugging Face on first start |
| Answer generation | `gemini-3.5-flash-lite` (set by `GEMINI_MODEL`) | Google Gemini API, `temperature=0`, JSON output mode |

## Design Choices

### How documents are split

Each policy is split on its numbered `## N. Title` headings, so **one chunk = one top-level section** (48 chunks in total). Text before the first numbered heading (the title and the version line) is not indexed.

**Why:** the sections are short (one to six bullet points) and each covers one topic, so a whole section is already a sensible retrieval unit. Splitting at headings means every chunk maps to exactly one `doc_id` and `section`, which is what the API contract's citations need. A fixed-size splitter could cut a rule in half or merge two sections, making citations ambiguous.

### Embedding model

`all-MiniLM-L6-v2`, with normalised vectors, so the dot product equals cosine similarity. The vectors are kept in an in-memory NumPy matrix.

**Why:** it is small (about 90 MB), free and fast on CPU, and it needs no second API key. With only 48 short chunks, a larger embedding model or a vector database would add cost and setup without a clear gain.

### How many chunks are retrieved

The **top 10** sections, roughly 20% of the corpus, are sent to Gemini.

**Why:** some questions span two documents. For example, Q11 needs the travel policy for the hotel limit and the expense policy for approvals. The smallest model's similarity ranking is not always precise: for Q7 the top hit was the IT policy's section 1, and the section actually needed (section 2) ranked lower. Ten short sections cost only a few thousand tokens, so retrieving generously and letting the LLM choose what to cite is cheaper than missing a section. The prompt tells the model to cite only the text it relies on.

### How refusal works

Refusal has three layers:

1. **Retrieval threshold.** If the best cosine similarity is below **0.40**, the service refuses without calling the LLM. On the test set, all answerable questions scored at least **0.450** (Q7) and all unanswerable ones scored at most **0.366** (Q15). 0.40 sits in that gap, so this is a heuristic tuned on 15 questions, not a guarantee.
2. **LLM judgement.** Questions above the threshold go to Gemini with instructions to use only the supplied text and to return `answered: false` when it is not enough. This is meant to catch questions that are on-topic but unanswerable, which retrieve relevant-looking sections that do not contain the answer.
3. **Citation validation.** If the model answers, every citation must point to a section that was actually retrieved, and its quote must appear word for word in that section (Markdown symbols and whitespace are ignored). If validation fails, or the JSON is malformed, the service asks Gemini once more. If the second attempt also fails, it returns **HTTP 500**, never `answered: false`, so a failure cannot be mistaken for a correct refusal.

## Technology Stack

- **Python 3.12+:** Application programming language.
- **FastAPI:** REST API framework.
- **Sentence Transformers:** Generates document and question embeddings.
- **all-MiniLM-L6-v2:** Pretrained sentence embedding model.
- **NumPy:** Performs vector similarity calculations.
- **Google Gemini API:** Generates answers from retrieved policy content.
- **Pydantic:** Validates request and response data.
- **Pytest:** Automated testing framework.
- **uv:** Python package and project management.

## Prerequisites

Before running the application, ensure you have:

- Python 3.12 or later.
- `uv` installed.
- A Google Gemini API key.
- Internet access for Gemini API requests and the initial embedding model download.

## Installation and Configuration

### 1. Clone the Repository

```bash
git clone https://github.com/UthmanTY/company_policy_qa.git
cd company_policy_qa
```

### 2. Install Dependencies

Install project dependencies using `uv`:

```bash
uv sync
```

### 3. Configure Environment Variables

Create a local `.env` file from `.env.example`:

```bash
# macOS / Linux
cp .env.example .env
```

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

Edit `.env` and set your Gemini API credentials:

```dotenv
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

> **Security:** Keep your real API key in your local `.env` file only. Never commit `.env` or expose API keys in source code, `.env.example`, or version control.

## Running the Application

Start the FastAPI server (defaults to port `8000`). The same command works on macOS, Linux and Windows:

```bash
uv run company-policy-qa
```

The first start downloads the embedding model (about 90 MB), so it can take a minute. Later starts are faster.

Once running, access the service at:

- **Health Check:** `http://127.0.0.1:8000/health`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

### Custom Port Configuration

Set the `PORT` environment variable before starting the server to use a different port (for example, `8001`):

```bash
# macOS / Linux
PORT=8001 uv run company-policy-qa
```

```powershell
# Windows PowerShell
$env:PORT = "8001"
uv run company-policy-qa
```

### Quick Test

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

## API Endpoints

### `GET /health`

Checks whether the application is running.

**Example Response:**

```json
{
  "status": "ok"
}
```

### `POST /ask`

Accepts an employee question and returns a policy-grounded answer with citations.

**Request Body:**

```json
{
  "question": "How many days of annual leave do I get after my probation ends?"
}
```

**Example Response:**

```json
{
  "question": "How many days of annual leave do I get after my probation ends?",
  "answered": true,
  "answer": "Full-time employees receive 20 working days of paid annual leave per calendar year after completing probation.",
  "citations": [
    {
      "doc_id": "01_annual_leave_policy",
      "section": "3",
      "quote": "Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation."
    }
  ]
}
```

### Response Behaviour

- `answered: true`: Policies contain information supporting the answer.
- `answered: false`: Supplied policies do not contain enough information to answer.
- **Citations:** Include `doc_id`, `section`, and supporting `quote`; unsupported questions return an empty `citations` array.

### Error Handling

- **`422`:** Invalid request (such as a missing, empty, or overly long question).
- **`500`:** Internal processing failure (such as an unavailable external AI service).

## Testing

The test suite covers document ingestion, chunking, retrieval, citation validation, refusal behaviour, and API endpoints.

```powershell
uv run pytest -v
```

### Test Results

All **26 automated tests** pass. The Gemini client is mocked, so the tests need no API key. Retrieval and generation quality are measured separately on the supplied evaluation questions.

## Evaluation

The assistant was evaluated on the 15 questions in `evaluation/test_questions.csv`.

### How outcomes are decided

`evaluation/evaluate.py` does **not** decide whether an answer is correct. It does two things:

1. **Automatic contract checks.** It checks the response shape, that citations are present if and only if the question was answered, that each cited `doc_id` and section exists, and that every quote appears word for word in the policy file.
2. **Human judgement.** The `outcome` and `notes` columns are copied from `evaluation/review.csv`, where each answer was checked by hand against the policies. A review is tied to the exact answer text it judged. If an answer has not been reviewed, or has changed since it was, the outcome is written as `TO_REVIEW` so it cannot be counted as correct by mistake.

### Running the Evaluation

Start the server in one terminal, then run this in a second terminal:

```powershell
uv run python evaluation/evaluate.py
```

If you changed `PORT`, the script uses it too, or you can set `EVAL_API_URL`. LLM wording can vary between runs, so after you have recorded reviews in `review.csv`, re-grade the existing `results.csv` without calling the API again:

```powershell
uv run python evaluation/evaluate.py --apply-reviews
```

### Evaluation Summary

| Metric | Result |
| --- | ---: |
| Total questions | 15 |
| Correct answers | 12 |
| Partially correct answers | 0 |
| Correct refusals | 3 |
| Failures (incorrect, wrong refusal, missed refusal) | 0 |

All 15 responses passed the automatic contract checks. Points worth noting from the manual review:

- **Q12, fixed during development.** An earlier version answered "you must repay 50% of the cost" without stating the amount, which would have been `partially_correct`. Prompt rule 9 (apply the policy to the figures in the question) was added, and the answer now states **NGN 150,000**.
- **Q4 and Q7 retrieval was marginal.** Their top similarity scores (0.467 and 0.450) were the closest of the answerable questions to the 0.40 refusal threshold. For Q7 the best-matching section was not the one needed; the answer was correct only because the needed section was still in the top 10.
- **Q13–Q15 were refused by the threshold alone.** The LLM never saw them, so the LLM-refusal layer is not tested by this question set. A manual check with a half-covered question ("Can I take sick days during probation, and do I get paid for overtime as a grade 3 employee?") returned `answered: true`. The answer covered the overtime part with a citation and said the policies do not cover the sick-leave part.
- **Q11 assumes an expense claim.** It does not mention that FIN-03 §2 says hotels are normally booked through the Travel Desk.

### Evaluation Limitations

Because the evaluation set contains only 15 fixed questions, these results describe performance on those questions; they do not guarantee accuracy on unseen questions. The gap between the answerable and unanswerable similarity scores is only about 0.08, so paraphrased or unusual questions could be wrongly refused or sent to the LLM.

## Project Structure

```text
company_policy_qa/
├── policies/                  # Company policy Markdown documents
├── src/
│   └── company_policy_qa/
│       ├── __init__.py        # Application entry point
│       ├── api.py             # FastAPI endpoints
│       ├── ingestion.py       # Policy document loading
│       ├── chunking.py        # Document section extraction
│       ├── retrieval.py       # Embeddings and similarity search
│       └── generation.py      # Gemini answer generation and citation validation
├── evaluation/
│   ├── test_questions.csv     # Supplied evaluation questions
│   ├── evaluate.py            # Evaluation script
│   ├── review.csv             # Manual judgement of each answer
│   └── results.csv            # Evaluation results
├── manual_checks/             # Development and manual verification scripts
├── tests/                     # Automated tests
├── .env.example               # Example environment configuration
├── .gitignore                # Git exclusions
├── .python-version            # Python version for the project
├── LICENSE                    # Project license
├── pyproject.toml             # Project configuration and dependencies
├── uv.lock                    # Locked dependency versions
└── README.md                  # Project documentation
```

## Limitations

- **Retrieval Threshold:** The `0.40` minimum similarity threshold is a heuristic calibrated against the supplied 15 evaluation questions. It is not a universal confidence measure and may require adjustment when the policy documents or question distribution changes.
- **Evaluation Dataset:** Only 15 predefined questions have been evaluated; unseen question accuracy is untested.
- **External API Dependency:** Generation relies on Google Gemini API availability and network connectivity.
- **Policy Coverage:** Answers are restricted to provided policy documents and do not infer or verify unstated company rules.
- **Model Limitations:** Retrieval and generation can still produce incomplete or incorrect results. Citation validation checks that quotes come from the source, not that the answer is semantically correct.
- **Partly covered questions:** If only part of a question is covered (for example, one of two sub-questions), the service returns `answered: true` and the answer says which part the policies do not cover. The contract has no "partially answered" state.
- **Latency and provider errors:** A typical request takes about 2 seconds. When Gemini is temporarily unavailable (for example `503` "high demand", which occurred during testing), times out or rate-limits, the call is retried automatically up to 3 times, with a 12-second timeout per try and a short back-off between tries. Permanent errors such as an invalid API key are not retried. A second, validation-driven generation is only started if the first finished within 10 seconds, so the worst case is about 51 seconds, under the 60-second limit. If Gemini is still unavailable after the retries, the service returns HTTP 500.
- **Gemini free-tier rate limit:** A free-tier Gemini API key allows **15 requests per minute** for this model. Sending questions faster than that makes Gemini return `429 RESOURCE_EXHAUSTED`, and the service returns HTTP 500 for those requests, because waiting for the quota to reset can take up to a minute. Use a paid-tier key, or keep the request rate under 15 per minute. Refused questions below the retrieval threshold do not call Gemini and do not count toward the limit.

## Results Summary

Results on the 15 questions in `evaluation/test_questions.csv` (full details in `evaluation/results.csv`):

| Outcome | Count |
| --- | ---: |
| Correct answers | 12 |
| Correct refusals | 3 |
| Failures (partially correct, incorrect, wrong refusal, missed refusal) | 0 |
