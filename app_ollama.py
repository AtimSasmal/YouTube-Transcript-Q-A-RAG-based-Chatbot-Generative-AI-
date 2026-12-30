# ============================================================
# YouTube Transcript Q&A (Streamlit App)
# ------------------------------------------------------------
# This app:
#   1. Loads a YouTube video's transcript
#   2. Splits and embeds it into a vector store (FAISS)
#   3. Lets you ask questions about the video content using a
#      local Ollama LLM (RAG pipeline)
# ============================================================

# ------------------------------------------------------------
# 1. Imports and Setup
# ------------------------------------------------------------
# Streamlit for the UI, YouTube Transcript API to fetch captions,
# and LangChain components to build a Retrieval-Augmented
# Generation (RAG) pipeline (text splitting, embeddings, vector
# store, and the LLM chain).
# ------------------------------------------------------------
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
import os
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------
# Ollama settings
# ------------------------------------------------------------
# Models must already be pulled in Ollama, and the Ollama server
# must be running. Change CHAT_MODEL to "qwen3:4b" to use Qwen.
# ------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = "gemma3:4b"
EMBED_MODEL = "nomic-embed-text:latest"

# ------------------------------------------------------------
# 2. Page Configuration
# ------------------------------------------------------------
# Set the Streamlit page title, icon, and layout. This must be
# the first Streamlit command called in the script.
# ------------------------------------------------------------
st.set_page_config(page_title="YouTube Transcript Q&A", page_icon="🎥", layout="wide")


# ------------------------------------------------------------
# 3. Helper Function — Extract Video ID
# ------------------------------------------------------------
# Users might paste a full YouTube URL (youtube.com/watch?v=...
# or youtu.be/...) or just the raw video ID. This function
# normalizes any of those into a plain video ID.
# ------------------------------------------------------------
def extract_video_id(url_or_id: str) -> str:
    """Extract a YouTube video ID from a full URL or return as-is if already an ID."""
    url_or_id = url_or_id.strip()
    if "youtube.com/watch?v=" in url_or_id:
        return url_or_id.split("watch?v=")[1].split("&")[0]
    if "youtu.be/" in url_or_id:
        return url_or_id.split("youtu.be/")[1].split("?")[0]
    return url_or_id


# ------------------------------------------------------------
# 4. Fetch Transcript
# ------------------------------------------------------------
# Pulls the English transcript for a given video ID using
# youtube-transcript-api and joins all the caption chunks into
# one continuous string. Cached with @st.cache_data so repeated
# requests for the same video don't re-fetch.
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str) -> str:
    api = YouTubeTranscriptApi()
    transcript_list = api.fetch(video_id, languages=["en"])
    return " ".join(chunk.text for chunk in transcript_list)


# ------------------------------------------------------------
# 5. Build the RAG Q&A Chain
# ------------------------------------------------------------
# This is the core pipeline:
#   - Split the transcript into overlapping chunks (so context
#     isn't lost at boundaries)
#   - Embed each chunk using the local nomic-embed-text model
#   - Store the embeddings in a FAISS vector index for
#     similarity search
#   - Retrieve the top 4 relevant chunks for a given question
#   - Generate an answer using a local Ollama chat model,
#     constrained to only use the retrieved context
#
# Cached with @st.cache_resource so the (expensive) index build
# only happens once per transcript.
# ------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_qa_chain(transcript: str):
    # Split transcript into overlapping text chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )
    chunks = splitter.split_text(transcript)

    # Embed chunks with the local Ollama embedding model and build
    # a FAISS vector store + retriever
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    vectorstore = FAISS.from_texts(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Set up the LLM (local model served by Ollama)
    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
    )

    # Prompt template constrains the model to only answer from context
    prompt = PromptTemplate.from_template("""
Answer the question based only on the following transcript context.
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {input}

Answer:
""")

    # Combine retriever + LLM into a single retrieval chain
    document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, document_chain)


# ------------------------------------------------------------
# 6. Answer a Question
# ------------------------------------------------------------
# A thin wrapper that runs a query through the retrieval chain
# and pulls out just the answer text from the response dict.
# ------------------------------------------------------------
def answer_question(query: str, retrieval_chain) -> str:
    response = retrieval_chain.invoke({"input": query})
    return response["answer"]


# ------------------------------------------------------------
# 7. Session State Initialization
# ------------------------------------------------------------
# Streamlit reruns the whole script on every interaction, so we
# use st.session_state to persist:
#   - messages  -> the chat history
#   - qa_chain  -> the built retrieval chain (so we don't
#                  rebuild it every rerun)
#   - video_id  -> which video is currently loaded
# ------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "video_id" not in st.session_state:
    st.session_state.video_id = None


# ------------------------------------------------------------
# 8. Sidebar — Load a Video
# ------------------------------------------------------------
# The sidebar handles the "load a new video" workflow:
#   1. Take a URL/ID input
#   2. On button click, extract the video ID, fetch the
#      transcript, and build the Q&A index
#   3. Handle errors gracefully (disabled captions, no English
#      transcript, other exceptions)
#   4. Show the loaded video and a "Clear chat" button once
#      something is loaded
# ------------------------------------------------------------
with st.sidebar:
    st.header("🎥 Load a video")

    video_input = st.text_input("YouTube URL or video ID", placeholder="e.g. Gfr50f6ZBvo")

    load_btn = st.button("Load transcript", use_container_width=True, type="primary")

    if load_btn:
        if not video_input:
            st.error("Please enter a YouTube URL or video ID.")
        else:
            # Normalize input into a plain video ID
            video_id = extract_video_id(video_input)

            # Fetch the transcript, handling common failure cases
            with st.spinner("Fetching transcript..."):
                try:
                    transcript = fetch_transcript(video_id)
                except TranscriptsDisabled:
                    st.error("No captions available for this video.")
                    transcript = None
                except NoTranscriptFound:
                    st.error("No English transcript found for this video.")
                    transcript = None
                except Exception as e:
                    st.error(f"Error fetching transcript: {e}")
                    transcript = None

            # Build the vector index / QA chain if we got a transcript
            if transcript:
                with st.spinner("Indexing transcript..."):
                    try:
                        st.session_state.qa_chain = build_qa_chain(transcript)
                        st.session_state.video_id = video_id
                        st.session_state.messages = []
                        st.success("Transcript loaded! Ask away below.")
                    except Exception as e:
                        st.error(f"Error building index: {e}")

    # Show the currently loaded video, if any
    if st.session_state.video_id:
        st.divider()
        st.caption("Currently loaded video")
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

    # Allow clearing the chat history
    if st.session_state.messages:
        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ------------------------------------------------------------
# 9. Main Chat Area
# ------------------------------------------------------------
# The main panel shows:
#   - A title and caption
#   - A prompt to load a video if none is loaded yet
#   - Otherwise, the full chat history, plus a chat input box
#     that runs new questions through the Q&A chain and appends
#     both the user question and assistant answer to `messages`
# ------------------------------------------------------------
st.title("🎥 YouTube Transcript Q&A")
st.caption("Load a video's transcript in the sidebar, then ask questions about its content.")

if not st.session_state.qa_chain:
    # No video loaded yet — prompt the user to load one
    st.info("👈 Enter a video URL/ID in the sidebar to get started.")
else:
    # Render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Handle new user input
    if query := st.chat_input("Ask something about the video..."):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = answer_question(query, st.session_state.qa_chain)
                except Exception as e:
                    answer = f"Error: {e}"
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


#Step - 1 :  python -m venv .venv
#Step - 2 : .\.venv\Scripts\Activate.ps1
#Additional Step : Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
#(if there it is showing some write issues)
#Step - 3 : pip install streamlit youtube-transcript-api langchain langchain-classic langchain-community langchain-ollama langchain-core faiss-cpu python-dotenv
#Step - 4 : ollama pull nomic-embed-text
#Step - 5 : streamlit run RAG-UTUBE\app_ollama.py

