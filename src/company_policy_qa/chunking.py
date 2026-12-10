from pathlib import Path

def parse_heading(heading: str) -> tuple[str, str] | None:
    """Extract the section number and title from a Markdown heading."""

    heading = heading.strip()

    # Only process top-level Markdown headings.
    if not heading.startswith("## "):
        return None

    parts = heading.split()

    # A valid heading must contain a section number and title.
    if len(parts) < 3:
        return None

    # Extract and validate the section number.
    section_number = parts[1]

    if not section_number.endswith("."):
        return None

    section_number = section_number[:-1]

    if not section_number.isdigit():
        return None

    # Extract the complete section title.
    section_title = " ".join(parts[2:])

    return section_number, section_title


def extract_sections(document: dict) -> list[dict]:
    """Extract numbered sections from a policy document."""

    sections = []
    current_section = None

    lines = document["content"].splitlines()

    for line in lines:
        heading_info = parse_heading(line)

        if heading_info is not None:
            # Save the previous section before starting another.
            if current_section is not None:
                current_section["text"] = "\n".join(
                    current_section["lines"]
                ).strip()

                del current_section["lines"]
                sections.append(current_section)

            section_number, section_title = heading_info

            current_section = {
                "section": section_number,
                "title": section_title,
                "lines": [line]
            }

        elif current_section is not None:
            current_section["lines"].append(line)

    # Save the final section.
    if current_section is not None:
        current_section["text"] = "\n".join(
            current_section["lines"]
        ).strip()

        del current_section["lines"]
        sections.append(current_section)

    return sections


def create_chunks(documents: list[dict]) -> list[dict]:
    """Convert policy documents into metadata-rich section chunks."""

    chunks = []

    for document in documents:
        doc_id = Path(document["filename"]).stem

        sections = extract_sections(document)

        for section in sections:
            chunk = {
                "doc_id": doc_id,
                "section": section["section"],
                "text": section["text"]
            }

            chunks.append(chunk)

    return chunks
