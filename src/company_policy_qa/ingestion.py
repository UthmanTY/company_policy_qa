from pathlib import Path


def load_policy_documents():
    """Load all Markdown policy documents from the policies directory."""

    policy_documents = []

    project_root = Path(__file__).resolve().parents[2]
    policy_directory = project_root / "policies"

    policy_files = list(policy_directory.glob("*.md"))

    for policy_file in policy_files:
        content = policy_file.read_text(encoding="utf-8")

        policy_document = {
            "filename": policy_file.name,
            "content": content,
        }

        policy_documents.append(policy_document)

    return policy_documents
