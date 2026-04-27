"""
Document processing module with advanced chunking strategies.
Supports PDF, DOCX, TXT, and images with OCR.
"""

import os
import hashlib
from typing import List, Dict, Any
from pathlib import Path
import PyPDF2
from docx import Document
from PIL import Image
import pytesseract
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    PythonCodeTextSplitter
)

class DocumentProcessor:
    """Handle document loading, parsing, and chunking"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Different splitters for different document types
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            length_function=len
        )
        
        self.code_splitter = PythonCodeTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
            ]
        )
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n"
                        text += page_text
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
        return text
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from Word document"""
        text = ""
        try:
            doc = Document(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join([cell.text for cell in row.cells])
                    text += row_text + "\n"
        except Exception as e:
            print(f"Error reading DOCX {file_path}: {e}")
        return text
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            # Try different encoding
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
    
    def extract_text_from_image(self, file_path: str) -> str:
        """Extract text from image using OCR"""
        try:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            return text
        except Exception as e:
            print(f"Error processing image {file_path}: {e}")
            return ""
    
    def smart_chunking(self, text: str, file_type: str = "txt") -> List[Dict[str, Any]]:
        """
        Apply intelligent chunking based on document structure
        """
        chunks = []
        
        # Choose splitter based on file type
        if file_type == "py":
            splitter = self.code_splitter
            raw_chunks = splitter.split_text(text)
        elif file_type == "md":
            md_chunks = self.markdown_splitter.split_text(text)
            raw_chunks = [chunk.page_content for chunk in md_chunks]
        else:
            raw_chunks = self.text_splitter.split_text(text)
        
        # Add metadata to each chunk
        for i, chunk_text in enumerate(raw_chunks):
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "chunk_id": i,
                    "length": len(chunk_text),
                    "file_type": file_type
                }
            })
        
        return chunks
    
    def process_document(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Main entry point for document processing
        Returns list of chunks with metadata
        """
        file_path = Path(file_path)
        file_extension = file_path.suffix.lower()
        
        # Extract text based on file type
        if file_extension == '.pdf':
            text = self.extract_text_from_pdf(str(file_path))
            doc_type = "pdf"
        elif file_extension == '.docx':
            text = self.extract_text_from_docx(str(file_path))
            doc_type = "docx"
        elif file_extension == '.txt':
            text = self.extract_text_from_txt(str(file_path))
            doc_type = "txt"
        elif file_extension in ['.png', '.jpg', '.jpeg']:
            text = self.extract_text_from_image(str(file_path))
            doc_type = "image"
        elif file_extension == '.py':
            text = self.extract_text_from_txt(str(file_path))
            doc_type = "py"
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        # Smart chunking
        chunks = self.smart_chunking(text, doc_type)
        
        # Add document metadata to each chunk
        file_hash = hashlib.md5(str(file_path).encode()).hexdigest()[:8]
        for chunk in chunks:
            chunk["metadata"].update({
                "source": file_path.name,
                "source_hash": file_hash,
                "file_type": doc_type
            })
        
        return chunks

# Example usage
if __name__ == "__main__":
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    # chunks = processor.process_document("sample.pdf")
    # print(f"Created {len(chunks)} chunks")