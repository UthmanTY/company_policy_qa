import os

import uvicorn


def main() -> None:
    """Start the Company Policy Q&A API server."""

    port = int(os.getenv("PORT", "8000"))

    uvicorn.run(
        "company_policy_qa.api:app",
        host="0.0.0.0",
        port=port,
    )
