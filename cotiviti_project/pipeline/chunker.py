from typing import List
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

def chunk_text(text: str, chunk_size: int = 1000) -> List[Document]:
    """Split plain text into LlamaIndex Document chunks.

    Parameters
    ----------
    text: str
        Full extracted text.
    chunk_size: int, optional
        Number of characters per chunk (default 1000).

    Returns
    -------
    List[Document]
        A list of LlamaIndex ``Document`` objects (or TextNode nodes) ready for downstream processing.
    """
    # Use a small overlap to preserve context at chunk boundaries
    overlap = min(100, chunk_size // 5)
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    # get_nodes_from_documents returns a list of TextNode objects, which are compatible with Document
    return splitter.get_nodes_from_documents([Document(text=text)])
