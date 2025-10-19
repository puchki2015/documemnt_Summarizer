FROM python:3.12-slim

# Expose Port
EXPOSE 8080

# Copy Files
COPY . /app

# Set Working Directory
WORKDIR /app

# Install Dependencies
RUN pip install -r requirements.txt

# Run Streamlit App
CMD ["streamlit", "run", "document_summarizer.py", "--server.port=8080", "--server.enableCORS", "false"]