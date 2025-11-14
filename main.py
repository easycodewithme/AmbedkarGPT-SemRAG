import os
import sys
import argparse

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def vector_store_exists(persist_directory: str) -> bool:
    try:
        return os.path.isdir(persist_directory) and len(os.listdir(persist_directory)) > 0
    except Exception:
        return False


def build_vector_store(
    speech_path: str,
    persist_directory: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
):
    loader = TextLoader(speech_path, encoding="utf-8")
    documents = loader.load()

    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    vectordb.persist()
    return vectordb


def load_vector_store(persist_directory: str):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    return vectordb


def make_qa_chain(vectordb: Chroma, k: int):
    retriever = vectordb.as_retriever(search_kwargs={"k": k})

    prompt_template = (
        "You are AmbedkarGPT, a helpful assistant.\n"
        "Use ONLY the context from the speech to answer.\n"
        "If the answer is not in the context, say: \n"
        "'I don't know based on the provided speech.'\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}\n\n"
        "Answer:"
    )
    prompt = ChatPromptTemplate.from_template(prompt_template)

    llm = Ollama(model="mistral", temperature=0.0)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, retriever


def run_cli():
    parser = argparse.ArgumentParser(
        description="AmbedkarGPT - CLI Q&A over speech.txt using LangChain + Chroma + Ollama"
    )
    parser.add_argument(
        "--speech-path",
        default="speech.txt",
        help="Path to the speech text file",
    )
    parser.add_argument(
        "--persist-dir",
        default=os.path.join("data", "chroma_db"),
        help="Directory to persist / load Chroma vector store",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the vector store from speech.txt",
    )
    parser.add_argument(
        "--k", type=int, default=3, help="Number of context chunks to retrieve"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Ask a single question and exit (non-interactive mode)",
    )

    args = parser.parse_args()

    if not os.path.exists(args.speech_path):
        print(f"ERROR: speech file not found at '{args.speech_path}'.")
        sys.exit(1)

    os.makedirs(args.persist_dir, exist_ok=True)

    if args.rebuild or not vector_store_exists(args.persist_dir):
        print("Building embeddings and vector store...")
        vectordb = build_vector_store(args.speech_path, args.persist_dir)
        print("Vector store built and persisted.")
    else:
        print("Loading existing vector store...")
        vectordb = load_vector_store(args.persist_dir)
        print("Vector store loaded.")

    rag_chain, retriever = make_qa_chain(vectordb, args.k)

    def ask(question: str):
        answer = rag_chain.invoke(question)
        print("\nAnswer:\n" + answer)
        sources = retriever.invoke(question)
        if sources:
            print("\nSources:")
            for i, doc in enumerate(sources, start=1):
                preview = doc.page_content.strip().replace("\n", " ")
                print(f"- chunk {i}: {preview[:200]}...")
        print()

    if args.question:
        ask(args.question)
        return

    print("Interactive Q&A. Type 'exit' to quit.")
    while True:
        try:
            q = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if q.lower() in {"exit", "quit"} or q == "":
            print("Goodbye.")
            break
        ask(q)


if __name__ == "__main__":
    run_cli()