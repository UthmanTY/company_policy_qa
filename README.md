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

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your Gemini API credentials:

```dotenv
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

> **Security:** Keep your real API key in your local `.env` file only. Never commit `.env` or expose API keys in source code, `.env.example`, or version control.

## Running the Application

Start the FastAPI server (defaults to port `8000`):

```powershell
uv run company-policy-qa
```

Once running, access the service at:

- **Health Check:** `http://127.0.0.1:8000/health`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

### Custom Port Configuration

Set the `PORT` environment variable before starting the server to use a different port (for example, `8001`):

```powershell
$env:PORT = "8001"
uv run company-policy-qa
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

All **16 automated tests** pass. Retrieval and generation are evaluated separately using the supplied evaluation dataset.

## Evaluation

The assistant was evaluated against the 15 questions in `evaluation/test_questions.csv`. The evaluation script queries the running API, records responses, and writes results to `evaluation/results.csv`.

### Running the Evaluation

Start the server in one terminal, then run in a second terminal:

```powershell
uv run python evaluation/evaluate.py
```

### Evaluation Summary

| Metric | Result |
| --- | ---: |
| Total questions | 15 |
| Correct answers | 12 |
| Correct refusals | 3 |
| Failed evaluations | 0 |

All 15 responses were manually reviewed against the supplied policy documents. The 12 supported questions received answers with verified citations, while the 3 unsupported questions were correctly refused.

### Evaluation Limitations

Because the evaluation set contains only 15 fixed questions, results reflect performance on those questions rather than a guarantee of accuracy on unseen queries.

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
- **Model Limitations:** Retrieval and generation can still produce incomplete or incorrect results; citation validation verifies source alignment rather than semantic correctness.