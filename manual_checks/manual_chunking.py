from company_policy_qa.ingestion import load_policy_documents
from company_policy_qa.chunking import create_chunks

documents = load_policy_documents()
chunks = create_chunks(documents)

target_sections = [
    ("01_annual_leave_policy", "5"),
    ("04_business_travel_policy", "4"),
    ("05_expense_reimbursement_policy", "3"),
    ("07_learning_and_development_policy", "4"),
]

for doc_id, section_number in target_sections:
    print(f"\n{'=' * 60}")
    print(f"{doc_id} | Section {section_number}")
    print("=" * 60)

    for chunk in chunks:
        if (
            chunk["doc_id"] == doc_id
            and chunk["section"] == section_number
        ):
            print(chunk["text"])
            break
