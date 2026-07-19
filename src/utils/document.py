from dataclasses import dataclass


@dataclass
class Document:
    """
    Represents one loaded document or page.
    """

    text: str
    metadata: dict