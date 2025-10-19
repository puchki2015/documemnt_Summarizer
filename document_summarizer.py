import streamlit as st
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from PyPDF2 import PdfReader
from docx import Document
from openai import OpenAI
import os

os.environ["OPENAI_API_KEY"] = ""
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_ENDPOINT"]="https://api.smith.langchain.com"
os.environ["LANGSMITH_API_KEY"]=""
os.environ["LANGSMITH_PROJECT"]="SUMMARIZER_AGENT"

# Initialize OpenAI client
# Set your API key as environment variable: OPENAI_API_KEY
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Define the state structure
class SummaryState(TypedDict):
    content: str
    summary: str
    messages: Annotated[list, add_messages]
    chunk_size: int
    model: str
    error: str

# Function to chunk large documents
def chunk_text(text: str, chunk_size: int = 12000) -> list[str]:
    """Split text into manageable chunks for processing."""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        current_length += len(word) + 1  # +1 for space
        if current_length > chunk_size:
            chunks.append(' '.join(current_chunk))
            current_chunk = [word]
            current_length = len(word)
        else:
            current_chunk.append(word)
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

# Preprocessing node
def preprocess_content(state: SummaryState) -> SummaryState:
    """Clean and prepare content for summarization."""
    content = state.get("content", "").strip()
    
    if not content:
        return {
            **state,
            "error": "No content to summarize"
        }
    
    # Clean up extra whitespace
    content = ' '.join(content.split())
    
    return {
        **state,
        "content": content,
        "error": ""
    }

# Summarization node
def summarize_content(state: SummaryState) -> SummaryState:
    """Generate summary using OpenAI API."""
    content = state.get("content", "")
    model = state.get("model", "gpt-4o")
    
    if not content:
        return {
            **state,
            "summary": "No content available for summarization.",
            "error": "Empty content"
        }
    
    try:
        # For large documents, chunk and summarize
        chunks = chunk_text(content, chunk_size=state.get("chunk_size", 12000))
        
        if len(chunks) == 1:
            # Single chunk - direct summarization
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert document summarizer. Provide comprehensive, well-structured summaries that capture the main points, key findings, and important details."},
                    {"role": "user", "content": f"""Please provide a comprehensive summary of the following document. 
Include the main points, key findings, and important details.

Document:
{content}

Summary:"""}
                ],
                max_tokens=2000,
                temperature=0
            )
            summary = response.choices[0].message.content
            
        else:
            # Multiple chunks - summarize each then create final summary
            chunk_summaries = []
            
            for i, chunk in enumerate(chunks):
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are an expert document summarizer. Provide clear, concise summaries."},
                        {"role": "user", "content": f"""Summarize this section of a larger document (Part {i+1} of {len(chunks)}):

{chunk}

Summary:"""}
                    ],
                    max_tokens=1000,
                    temperature=0
                )
                chunk_summaries.append(response.choices[0].message.content)
            
            # Combine chunk summaries into final summary
            combined = "\n\n".join([f"Section {i+1}: {s}" for i, s in enumerate(chunk_summaries)])
            
            final_response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert at synthesizing information and creating cohesive summaries."},
                    {"role": "user", "content": f"""Create a cohesive final summary from these section summaries:

{combined}

Provide a comprehensive overview that ties all sections together:"""}
                ],
                max_tokens=2000,
                temperature=0
            )
            summary = final_response.choices[0].message.content
        
        return {
            **state,
            "summary": summary,
            "messages": [{"role": "assistant", "content": summary}]
        }
        
    except Exception as e:
        return {
            **state,
            "summary": f"Error generating summary: {str(e)}",
            "error": str(e)
        }

# Build the LangGraph workflow
def create_summary_graph():
    """Create and compile the summarization graph."""
    workflow = StateGraph(SummaryState)
    
    # Add nodes
    workflow.add_node("preprocess", preprocess_content)
    workflow.add_node("summarize", summarize_content)
    
    # Add edges
    workflow.add_edge(START, "preprocess")
    workflow.add_edge("preprocess", "summarize")
    workflow.add_edge("summarize", END)
    
    return workflow.compile()

# Extract text from files
def extract_text_from_pdf(file) -> str:
    """Extract text from PDF file."""
    try:
        pdf_reader = PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""

def extract_text_from_docx(file) -> str:
    """Extract text from Word document."""
    try:
        doc = Document(file)
        text = ""
        for paragraph in doc.paragraphs:
            if paragraph.text:
                text += paragraph.text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {str(e)}")
        return ""

# Streamlit UI
def main():
    st.set_page_config(
        page_title="Document Summarizer",
        page_icon="📄",
        layout="wide"
    )
    
    st.title("📄 Document Summarizer with LangGraph & OpenAI")
    st.markdown("Upload a PDF or Word document to generate an AI-powered summary")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model = st.selectbox(
            "Select OpenAI Model",
            options=["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
            index=0,
            help="Choose the OpenAI model for summarization"
        )
        
        chunk_size = st.slider(
            "Chunk Size (characters)",
            min_value=500,
            max_value=2000,
            value=600,
            step=100,
            help="Size of text chunks for processing large documents"
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        This app uses LangGraph and OpenAI to:
        - Extract text from documents
        - Process large documents in chunks
        - Generate comprehensive summaries
        
        **Supported Models:**
        - GPT-4o (recommended)
        - GPT-4o-mini (faster, economical)
        - GPT-4-turbo
        - GPT-3.5-turbo (economical)
        """)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx"],
        help="Upload a PDF or Word document"
    )
    
    if uploaded_file:
        st.success(f"✅ File uploaded: {uploaded_file.name}")
        
        # Extract content
        with st.spinner("📖 Extracting text from document..."):
            file_type = uploaded_file.name.split(".")[-1].lower()
            
            if file_type == "pdf":
                content = extract_text_from_pdf(uploaded_file)
            elif file_type == "docx":
                content = extract_text_from_docx(uploaded_file)
            else:
                st.error("Unsupported file type")
                return
        
        if content:
            # Display document stats
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Characters", f"{len(content):,}")
            with col2:
                st.metric("Words", f"{len(content.split()):,}")
            with col3:
                num_chunks = len(chunk_text(content, chunk_size))
                st.metric("Processing Chunks", num_chunks)
            
            # Generate summary button
            if st.button("🚀 Generate Summary", type="primary"):
                with st.spinner(f"🤖 Generating summary with {model}..."):
                    # Create and run the graph
                    summary_graph = create_summary_graph()
                    
                    result = summary_graph.invoke({
                        "content": content,
                        "summary": "",
                        "messages": [],
                        "chunk_size": chunk_size,
                        "model": model,
                        "error": ""
                    })
                    
                    if result.get("error") and result["error"]:
                        st.error(f"❌ Error: {result['error']}")
                    else:
                        st.subheader("📋 Summary")
                        st.markdown(result.get("summary", "No summary generated"))
                        
                        # Download summary button
                        st.download_button(
                            label="📥 Download Summary",
                            data=result.get("summary", ""),
                            file_name=f"summary_{uploaded_file.name}.txt",
                            mime="text/plain"
                        )
                        
                        # Show original text in expander
                        with st.expander("📄 View Original Text"):
                            st.text_area(
                                "Document Content",
                                content,
                                height=300,
                                disabled=True
                            )
        else:
            st.error("❌ Failed to extract content from the document.")
    else:
        # Show instructions
        st.info("👆 Upload a document to get started")
        
        st.markdown("### How to use:")
        st.markdown("""
        1. **Select a model**: Choose from GPT-4o, GPT-4-turbo, or GPT-3.5-turbo
        2. **Upload a document**: Click the upload button and select a PDF or DOCX file
        3. **Adjust settings**: Use the sidebar to configure chunk size if needed
        4. **Generate summary**: Click the button to create your summary
        5. **Download**: Save the summary as a text file
        """)
        
        # st.markdown("### Requirements:")
        # st.code("""pip install streamlit langgraph openai PyPDF2 python-docx""", language="bash")
        
        # st.markdown("### Set API Key:")
        # st.code("""export OPENAI_API_KEY='your-api-key-here'""", language="bash")

if __name__ == "__main__":
    # Check for API key
    if not os.environ.get("OPENAI_API_KEY"):
        st.error("⚠️ Please set the OPENAI_API_KEY environment variable")
        st.stop()
    
    main()