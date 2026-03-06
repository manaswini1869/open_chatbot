from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
import streamlit as st
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import os
from langchain_community.vectorstores import FAISS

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

    # generate embedding
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv('OPENAI_API_KEY'),
    )

    # store embedding in vector db
    vector_store = FAISS.from_texts(
        chunks, embeddings
    )

    # get user questions
    user_question = st.text_input("Type your question here")


    # generate answer 
    # question -> embeddings -> similarity search -> results to LLM -> response

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k":4}
    )

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    # define the llm and prompt
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=1000,
        openai_api_key=os.getenv('OPENAI_API_KEY')
    )

    # provide the prompts
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document. Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, ans explanations to give a thorough response.\n"
         "3. If the context mentions related information, include it to give fuler picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
         ("human","{question}")
    ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    if user_question:
        response = chain.invoke(user_question)
        st.write(response)



