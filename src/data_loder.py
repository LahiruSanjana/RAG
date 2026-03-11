from pathlib import Path
from typing import List, Dict, Any
from langchain_community.document_loaders import PyPDFLoader,TextLoader,CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader

def load_all_documents(data_dir:str)-> List[Any]:
    """
       Load all supported documents from the specified directory and return a list of documents.
         Supported formats include PDF, DOCX, XLSX, CSV, and JSON.
    """

    # Use project root data folder
    data_path = Path(data_dir).resolve()
    print(f"Loading documents from: {data_path}")
    documents = []

    # Load PDF files
    pdf_files = list(data_path.glob('**/*.pdf'))
    print(f"[DEBUG] Found {len(pdf_files)} PDF files:{[str(f) for f in pdf_files]}")
    for pdf_file in pdf_files:
        print(f"Loading PDF: {pdf_file}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} pages from {pdf_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error loading PDF {pdf_file}: {e}")
    
    # Text files
    text_files = list(data_path.glob('**/*.txt'))
    print(f"[DEBUG] Found {len(text_files)} text files:{[str(f) for f in text_files]}")
    for txt_file in text_files:
        print(f"Loading text file: {txt_file}")
        try:
            loader = TextLoader(str(txt_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} documents from {txt_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error loading text file {txt_file}: {e}")

    # CSV files
    csv_files = list(data_path.glob('**/*.csv'))
    print(f"[DEBUG] Found {len(csv_files)} CSV files:{[str(f) for f in csv_files]}")
    for csv_file in csv_files:
        print(f"Loading CSV file: {csv_file}")
        try:
            loader = CSVLoader(str(csv_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} documents from {csv_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error loading CSV file {csv_file}: {e}")

    # Excel files
    excel_files = list(data_path.glob('**/*.xlsx'))
    print(f"[DEBUG] Found {len(excel_files)} Excel files:{[str(f) for f in excel_files]}")
    for excel_file in excel_files:
        print(f"Loading Excel file: {excel_file}")
        try:
            loader = UnstructuredExcelLoader(str(excel_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} documents from {excel_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error loading Excel file {excel_file}: {e}")

    # Word documents
    docx_files = list(data_path.glob('**/*.docx'))
    print(f"[DEBUG] Found {len(docx_files)} DOCX files:{[str(f) for f in docx_files]}")
    for docx_file in docx_files:
        print(f"Loading DOCX file: {docx_file}")
        try:
            loader = Docx2txtLoader(str(docx_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} documents from {docx_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error loading DOCX file {docx_file}: {e}")

    # JSON files
    json_files = list(data_path.glob('**/*.json'))
    print(f"[DEBUG] Found {len(json_files)} JSON files:{[str(f) for f in json_files]}")
    for json_file in json_files:
        print(f"Loading JSON file: {json_file}")
        try:
            loader = JSONLoader(str(json_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} documents from {json_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error loading JSON file {json_file}: {e}")

    return documents

# Example of how to use the function
if __name__ == "__main__":
    docs = load_all_documents("data")
    print(f"Total documents loaded: {len(docs)}")
    print(f"Sample document: {docs[0] if docs else 'No documents loaded'}")