# CampusAI – Intelligent Document Assistant

CampusAI is a local Streamlit application for asking questions about uploaded PDF
documents. It retrieves page-aware passages from a local ChromaDB index. Demo Mode
works without an API key by returning a retrieved document excerpt with its source;
Google Gemini can optionally generate a concise answer from the same evidence.
When retrieval finds no sufficiently relevant evidence, the assistant responds:

> I couldn't find this information in the uploaded documents.

## Problem statement

Finding a specific policy, date, or requirement in long campus documents can take
time. CampusAI makes those documents searchable through natural-language questions
and shows which file and page informed each answer.

## Features

- Upload one or more PDF files and validate their file type.
- Extract text per page, with clear handling for unreadable, encrypted, and
  image-only PDFs.
- Split text into overlapping chunks while retaining source and page metadata.
- Embed document passages and questions with `all-MiniLM-L6-v2`.
- Persist embeddings and source text in a local ChromaDB collection.
- Replace previously indexed content for a document instead of accumulating
  stale chunks.
- Use Demo Mode without an API key to test retrieval and show a real document
  excerpt as a sample response.
- Optionally use Gemini to answer from retrieved evidence when a key is configured.
- Display source filenames and page numbers below answers.
- Keep chat history for the current Streamlit session; clear it or the local
  document collection from the sidebar.

## Architecture

```text
PDF uploads
    │
    ▼
app.py ──► pdf_processor.py ──► page-aware overlapping chunks
                                      │
                                      ▼
                              embeddings.py
                                      │
                                      ▼
                         vector_store.py / ChromaDB

Question ──► embeddings.py ──► Chroma similarity search
                                      │
                                      ▼
                           relevance threshold
                              │           │
                       no evidence    evidence found
                              │           │
                       fixed refusal    ┌─ Demo: retrieved excerpt
                                        └─ Gemini (optional): generated answer
                                                       │
                                                       ▼
                                           answer + source pages
```

### Development sequence

1. Establish Python 3.10 dependencies and keep credentials out of source control.
2. Implement page-aware PDF extraction and overlapping text chunking.
3. Add a shared Sentence Transformer embedding model and persistent Chroma storage.
4. Add document-grounded Demo Mode, optional Gemini answers, and a deterministic
   not-found response.
5. Connect document processing, answer modes, source management, and chat history
   in Streamlit.
6. Run focused tests for extraction, chunking, vector retrieval, demo answers, and
   refusal behavior.

## Technology stack

- Python 3.10
- Streamlit
- Google GenAI SDK (`google-genai`)
- Sentence Transformers (`all-MiniLM-L6-v2`)
- ChromaDB
- PyPDF, NumPy, and python-dotenv

## Project structure

```text
campus-ai/
├── app.py
├── modules/
│   ├── __init__.py
│   ├── chatbot.py
│   ├── embeddings.py
│   ├── pdf_processor.py
│   └── vector_store.py
├── data/
│   └── uploaded_documents/
├── screenshots/
├── tests/
│   ├── test_chatbot.py
│   ├── test_pdf_processor.py
│   └── test_vector_store.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation (Windows PowerShell)

Install Python 3.10, then run these commands from the project directory:

```powershell
Set-Location C:\Users\varshini\campus-ai
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, allow scripts for the current terminal only
with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate
the environment again.

The Sentence Transformer model downloads the first time embeddings are generated.
The model is cached by the Sentence Transformers library for subsequent runs.

## Environment configuration

No API key is required to launch or use Demo Mode. To optionally enable Gemini,
create a local `.env` from the example and add a Google Gemini API key:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `GEMINI_API_KEY` in `.env`. The optional `GEMINI_MODEL` setting defaults to
`gemini-2.5-flash`. Select **Gemini** in the sidebar when a key is configured;
otherwise CampusAI runs in **Demo Mode**. Never commit `.env`; it is excluded by
`.gitignore`.

## Run the application

```powershell
Set-Location C:\Users\varshini\campus-ai
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the local URL printed by Streamlit. Add PDFs in the sidebar, select **Process
documents**, and ask a question in the chat input. Demo Mode returns a relevant
excerpt from an uploaded document without contacting Gemini. Use the sidebar
controls to switch to Gemini (if configured), remove individual files, clear all
indexed documents, start a new chat, or clear the current conversation.

## Run tests

```powershell
python -m pytest -q
```

The tests cover page extraction and metadata, chunk overlap, vector similarity
search and document replacement, and refusal when retrieval does not find evidence.
They do not require a Gemini API key or make live Gemini calls.

## Privacy and configuration notes

- The original PDF bytes are held in Streamlit session memory while pending and
  are not copied into the repository or written into `data/uploaded_documents`.
- Extracted chunks and embeddings are persisted locally under `data/chroma/`.
- Demo Mode keeps question answering local. If Gemini is enabled, the Gemini API
  receives the user's question and retrieved excerpts. Do not process sensitive
  material unless your organization's Gemini terms and data-handling rules permit it.
- The Gemini key and generated Chroma files are ignored by Git.
- The relevance threshold is a conservative retrieval filter, not a guarantee
  that an LLM can never produce an unsupported statement. Check the displayed
  source pages when accuracy is important.

## Screenshots

The `screenshots/` directory is reserved for application captures. Add a screenshot
there after launching the application, then link it here, for example:

```markdown
![CampusAI dashboard](screenshots/dashboard.png)
```

## Future enhancements

- OCR for scanned or image-only PDFs.
- Multi-user authentication and isolated document collections.
- Configurable chunking and retrieval evaluation.
- Hybrid keyword and semantic search with reranking.
- Exportable answers and conversation history.
- Automated UI and end-to-end tests with a mocked Gemini client.
