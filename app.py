
import time
import streamlit as st

from src.document_loader import load_document
from src.text_splitter import split_documents
from src.embeddings import EmbeddingEngine
from src.vector_store import VectorStore
from src.rag_engine import RAGEngine


st.set_page_config(
    
    page_title="Enterprise RAG Platform",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #151E30;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #818CF8;
    font-weight: 700;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stChatMessage"] {
    background-color: #151E30;
    border: 1px solid #263449;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] {
    border-radius: 12px;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_embedding_engine():
    return EmbeddingEngine()


defaults = {
    "vector_store": None,
    "messages": [],
    "document_count": 0,
    "chunk_count": 0,
    "word_count": 0,
    "processed_files": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def display_sources(sources):

    if not sources:
        return

    with st.expander("View retrieved sources"):

        for index, source in enumerate(sources, start=1):

            page = source.get("page")
            location = f" | Page {page}" if page else ""

            st.markdown(
                f"**[{index}] {source['source']}{location}**"
            )

            st.caption(
                f"Cosine similarity: {source['score']:.3f}"
            )

            st.write(source["text"])
            st.divider()


st.title("🧠 Enterprise RAG Knowledge Intelligence")

st.caption(
    "AI-powered document intelligence and semantic search"
)


with st.sidebar:

    st.header("Document Management")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    st.caption(
        "Document excerpts are sent to Groq when you "
        "ask a question. Avoid uploading sensitive data."
    )

    st.divider()

    st.header("Retrieval Settings")

    chunk_size = st.slider(
        "Chunk size (words)",
        min_value=50,
        max_value=250,
        value=150,
        step=25
    )

    overlap = st.slider(
        "Chunk overlap (words)",
        min_value=0,
        max_value=chunk_size - 1,
        value=min(30, chunk_size - 1)
    )

    top_k = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=10,
        value=5
    )

    process_button = st.button(
        "Process Documents",
        type="primary",
        use_container_width=True
    )

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    if st.button(
        "Reset Workspace",
        use_container_width=True
    ):

        for key, value in defaults.items():
            st.session_state[key] = value

        st.rerun()


if process_button:

    if not uploaded_files:
        st.warning("Please upload at least one document.")

    else:

        documents = []
        processed_files = []

        progress = st.progress(0)

        try:

            with st.spinner("Extracting document content..."):

                for index, uploaded_file in enumerate(
                    uploaded_files
                ):

                    try:

                        extracted = load_document(
                            uploaded_file.getvalue(),
                            uploaded_file.name
                        )

                        if extracted:

                            documents.extend(extracted)

                            processed_files.append(
                                uploaded_file.name
                            )

                        else:
                            st.warning(
                                f"No text found in "
                                f"{uploaded_file.name}"
                            )

                    except Exception as error:

                        st.error(
                            f"Could not process "
                            f"{uploaded_file.name}: {error}"
                        )

                    progress.progress(
                        int(
                            (index + 1)
                            / len(uploaded_files)
                            * 40
                        )
                    )

            if not documents:

                st.error("No readable document content found.")

            else:

                with st.spinner("Creating document chunks..."):

                    chunks = split_documents(
                        documents,
                        chunk_size=chunk_size,
                        overlap=overlap
                    )

                    progress.progress(60)

                with st.spinner("Generating embeddings..."):

                    embedding_engine = get_embedding_engine()

                    texts = [
                        chunk["text"]
                        for chunk in chunks
                    ]

                    embeddings = (
                        embedding_engine.embed_documents(texts)
                    )

                    progress.progress(85)

                with st.spinner("Building FAISS index..."):

                    vector_store = VectorStore()

                    vector_store.build_index(
                        embeddings,
                        chunks
                    )

                    st.session_state.vector_store = vector_store

                    st.session_state.document_count = len(
                        processed_files
                    )

                    st.session_state.chunk_count = len(chunks)

                    st.session_state.word_count = sum(
                        len(doc["text"].split())
                        for doc in documents
                    )

                    st.session_state.processed_files = (
                        processed_files
                    )

                    st.session_state.messages = []

                    progress.progress(100)

                st.success(
                    "Documents processed successfully!"
                )

        except Exception as error:

            st.error(f"Processing failed: {error}")

        finally:

            progress.empty()


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Documents",
    st.session_state.document_count
)

col2.metric(
    "Text Chunks",
    st.session_state.chunk_count
)

col3.metric(
    "Total Words",
    st.session_state.word_count
)

col4.metric(
    "Embedding Dimensions",
    384 if st.session_state.vector_store else 0
)


if st.session_state.processed_files:

    with st.expander("Processed Documents"):

        for filename in st.session_state.processed_files:
            st.write(f"📄 {filename}")


st.divider()

st.subheader("Document Intelligence Assistant")


if st.session_state.vector_store is None:

    st.info(
        "Upload and process documents to start asking questions."
    )


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            display_sources(message["sources"])

        if message.get("latency") is not None:

            st.caption(
                f"Response time: {message['latency']:.2f}s"
            )


question = st.chat_input(
    "Ask a question about your documents...",
    disabled=st.session_state.vector_store is None
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Retrieving and analysing documents..."):

                start_time = time.perf_counter()

                embedding_engine = get_embedding_engine()

                rag_engine = RAGEngine(
                    embedding_engine,
                    st.session_state.vector_store
                )

                result = rag_engine.generate_answer(
                    question,
                    top_k=top_k
                )

                latency = time.perf_counter() - start_time

            st.markdown(result["answer"])

            display_sources(result["sources"])

            st.caption(
                f"Response time: {latency:.2f}s"
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "latency": latency
            })

        except Exception as error:

            error_message = f"Unable to generate answer: {error}"

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })


st.divider()

st.caption(
    "Enterprise RAG Platform | "
    "Python · FAISS · Sentence Transformers · Groq"
)
