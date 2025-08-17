# utilities/rag.py

from dotenv import load_dotenv
load_dotenv()

import os
import asyncio
import nest_asyncio

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = ""

# nest_asyncio
nest_asyncio.apply()

# LangChain & LLM imports
from langgraph.graph import StateGraph, START
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain import hub
from langchain_core.documents import Document
from typing_extensions import TypedDict, List


# Define State LangGraph
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str


# Kelas RAG
class RAG:
    def __init__(self):
        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(asyncio.new_event_loop())

        self.graph_builder = StateGraph(State)

        self.graph_builder.add_node("retrieve", self.retrieve)
        self.graph_builder.add_node("generate", self.generate)

        self.graph_builder.add_edge(START, "retrieve")
        self.graph_builder.add_edge("retrieve", "generate")

        self.graph = self.graph_builder.compile()

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

        self.prompt = hub.pull("rlm/rag-prompt")
        self.vector_store = None

    def load_vector_store(self):
        """Load FAISS index dari disk."""
        if self.vector_store is None:
            self.vector_store = FAISS.load_local(
                "faiss_index",
                self.embeddings,
                allow_dangerous_deserialization=True
            )

    def retrieve(self, state: State):
        """Langkah retrieve: cari dokumen relevan."""
        if self.vector_store is None:
            self.load_vector_store()
        retrieved_docs = self.vector_store.similarity_search(state["question"])
        return {"context": retrieved_docs}

    def generate(self, state: State):
        docs_content = "\n\n".join([doc.page_content for doc in state["context"]])
        messages = self.prompt.invoke({
            "question": state["question"],
            "context": docs_content
        })
        response = self.llm.invoke(messages)
        return {"answer": response.content}