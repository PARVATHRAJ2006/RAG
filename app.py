import streamlit as st
import os
from dotenv import load_dotenv
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Streamlit App UI
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("📄 PDF RAG Chatbot")
st.markdown("Upload a PDF document and ask questions about it!")

# Initialize session state for messages and vector store
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Sidebar for configuration and file upload
with st.sidebar:
    st.header("Configuration")
    google_api_key = st.text_input("Google API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
    
    if google_api_key:
        os.environ["GOOGLE_API_KEY"] = google_api_key
        
    model_name = st.selectbox("LLM Model", ["gemini-3.5-flash", "gemini-3.1-pro", "gemini-3-flash"], index=0)
    
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    
    if uploaded_file and google_api_key and st.session_state.vector_store is None:
        with st.spinner("Processing PDF..."):
            # Save uploaded file to a temporary location
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name
            
            try:
                # Load PDF
                loader = PyPDFLoader(tmp_path)
                documents = loader.load()
                
                # Split text into chunks
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = text_splitter.split_documents(documents)
                
                # Create embeddings and vector store
                embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
                vector_store = Chroma.from_documents(chunks, embeddings)
                
                st.session_state.vector_store = vector_store
                st.success("PDF processed successfully!")
            except Exception as e:
                st.error(f"Error processing PDF: {e}")
            finally:
                # Clean up temp file
                os.unlink(tmp_path)

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your PDF"):
    if not google_api_key:
        st.error("Please enter your Google API Key in the sidebar.")
    elif st.session_state.vector_store is None:
        st.error("Please upload a PDF first.")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Initialize LLM
                    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
                    
                    # Create prompt template
                    system_prompt = (
                        "You are an assistant for question-answering tasks. "
                        "Use the following pieces of retrieved context to answer the question. "
                        "If you don't know the answer, say that you don't know. "
                        "Use three sentences maximum and keep the answer concise."
                        "\n\n"
                        "{context}"
                    )
                    prompt_template = ChatPromptTemplate.from_messages([
                        ("system", system_prompt),
                        ("human", "{input}"),
                    ])
                    
                    # Create chain
                    question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
                    retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
                    
                    # Get response
                    response = rag_chain.invoke({"input": prompt})
                    answer = response["answer"]
                    
                    st.markdown(answer)
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                except Exception as e:
                    st.error(f"Error generating answer: {e}")
