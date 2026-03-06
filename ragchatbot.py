import streamlit as st
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.header("My Chatbot")

# Uploading the file
with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type="PDF")

# extract contents from the pdf and chunk it
if file:
    #extract text from it
    with pdfplumber.open(file) as pdf:
        text = ''
        for page in pdf.pages:
            text += page.extract_text() + "\n"

    #split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n","\n", ". ", " ", ""]
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    






