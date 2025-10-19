📄 Code Summary: LangGraph Document Summarizer Application
Purpose
A Streamlit web application that uses LangGraph workflow and OpenAI's GPT models to automatically summarize PDF and Word documents.
Key Components
1. Technology Stack

LangGraph: Orchestrates the summarization workflow with state management
OpenAI API: Powers the AI summarization (GPT-4o, GPT-4o-mini, GPT-4-turbo, GPT-3.5-turbo)
Streamlit: Provides the web interface
PyPDF2 & python-docx: Extract text from documents
LangSmith: Enabled for tracing and monitoring

2. Workflow Architecture
The app uses a 2-node LangGraph pipeline:

Preprocess Node: Cleans and validates document content
Summarize Node: Generates AI summaries using OpenAI

3. Smart Text Chunking

Splits large documents into manageable pieces (configurable: 500-2000 characters)
Preserves word boundaries (never splits words mid-character)
For multi-chunk documents:

Summarizes each chunk individually
Combines chunk summaries into a cohesive final summary



4. Features

✅ Supports PDF and DOCX files
✅ Multiple GPT model options
✅ Adjustable chunk size (500-2000 chars via slider)
✅ Document statistics (characters, words, chunks)
✅ Download summary as text file
✅ View original document text
✅ LangSmith tracing for debugging

5. User Interface

Sidebar: Model selection and chunk size configuration
Main area: File upload, statistics, summary generation, and results
Clean UX: Progress indicators, success/error messages, expandable sections

How It Works

User uploads a PDF/DOCX file
Text is extracted from the document
Content flows through LangGraph workflow: START → preprocess → summarize → END
AI generates summary (handles both small and large documents)
User can view, download, or compare with original text

Notable Code Features

Environment variables for API keys (OpenAI & LangSmith)
Temperature set to 0 for consistent, deterministic summaries
Comprehensive error handling throughout
TypedDict for strong typing in state management
Modular design with separate functions for extraction, chunking, and summarization

Configuration

Default chunk size: 600 characters (adjustable 500-2000)
Default model: GPT-4o
Max tokens: 2000 for full summaries, 1000 for chunk summaries

This is a production-ready application with robust error handling, user-friendly interface, and efficient document processing! 🚀