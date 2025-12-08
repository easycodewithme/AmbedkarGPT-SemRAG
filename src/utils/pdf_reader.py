"""
PDF Reader Utility
SemRAG Architecture

Extracts text from PDF files using PyMuPDF (fitz).
"""

import os
from typing import Optional


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract full text from a PDF file.
    
    Args:
        pdf_path: Path to PDF file.
        
    Returns:
        Extracted text as string.
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist.
        ImportError: If PyMuPDF is not installed.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError(
            "PyMuPDF is required for PDF processing. "
            "Install with: pip install PyMuPDF"
        )
    
    text_parts = []
    
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc):
            page_text = page.get_text()
            if page_text.strip():
                text_parts.append(page_text)
    
    full_text = "\n\n".join(text_parts)
    
    # Clean up common PDF artifacts
    full_text = full_text.replace('\x00', '')  # Null chars
    full_text = ' '.join(full_text.split())  # Normalize whitespace
    
    return full_text


def extract_text_with_metadata(pdf_path: str) -> dict:
    """
    Extract text from PDF with page-level metadata.
    
    Args:
        pdf_path: Path to PDF file.
        
    Returns:
        Dict with 'full_text', 'pages', 'metadata'.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        import fitz
    except ImportError:
        raise ImportError(
            "PyMuPDF is required for PDF processing. "
            "Install with: pip install PyMuPDF"
        )
    
    pages = []
    
    with fitz.open(pdf_path) as doc:
        metadata = doc.metadata
        
        for page_num, page in enumerate(doc):
            page_text = page.get_text()
            pages.append({
                'page_num': page_num + 1,
                'text': page_text.strip(),
                'char_count': len(page_text)
            })
    
    full_text = "\n\n".join([p['text'] for p in pages if p['text']])
    full_text = ' '.join(full_text.split())
    
    return {
        'full_text': full_text,
        'pages': pages,
        'metadata': metadata,
        'total_pages': len(pages),
        'total_chars': len(full_text)
    }
