from __future__ import annotations

"""Simple English notes for `generate_project_docs_data.py`."""

from localise_workspace_to_english import rewrite_data_docs, rewrite_docs


def main() -> None:
    """Regenerate English documentation and data metadata."""
    rewrite_docs()
    rewrite_data_docs()


if __name__ == "__main__":
    main()
