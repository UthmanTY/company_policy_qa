from src.company_policy_qa.ingestion import load_policy_documents

documents = load_policy_documents()

print(f"Documents loaded: {len(documents)}")

for document in documents:
    print(document["filename"])
