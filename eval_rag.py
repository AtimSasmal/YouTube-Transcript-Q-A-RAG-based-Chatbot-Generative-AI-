"""Evaluate the YouTube transcript RAG pipeline used in app_ollama.py.

Usage:
  python eval_rag.py dump VIDEO_ID              # print timestamped transcript, for labelling
  python eval_rag.py run testset.json           # evaluate the app's current settings
  python eval_rag.py run testset.json --chunk-size 1000 --overlap 150 --name big-chunks
"""
import argparse
import csv
import json
import os
import re
import statistics
import time
from datetime import datetime

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Same prompt as app_ollama.py. Keep the two in step.
PROMPT = PromptTemplate.from_template("""
Answer the question based only on the following transcript context.
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {input}

Answer:
""")

CORRECT_PROMPT = """You are grading an answer.
Question: {question}
Reference answer: {reference}
Candidate answer: {answer}
Does the candidate state the same key facts as the reference? Reply with only YES or NO."""

FAITHFUL_PROMPT = """You are checking an answer against its source.
Source:
{context}

Answer: {answer}
Is every claim in the answer supported by the source? Reply with only YES or NO."""

REFUSAL = re.compile(
    r"(don't know|do not know|not (mentioned|in the|provided|covered)|"
    r"doesn't (say|mention)|does not (say|mention)|cannot (answer|determine))", re.I)


def fetch_segments(video_id):
    fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
    return [(s.text, s.start, s.duration) for s in fetched]


def build_chunks(segments, size, overlap):
    """Chunk exactly as the app does, and attach a time range to every chunk."""
    text = " ".join(s[0] for s in segments)
    offsets, pos = [], 0
    for seg_text, start, duration in segments:
        offsets.append((pos, pos + len(seg_text), start, start + duration))
        pos += len(seg_text) + 1
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        add_start_index=True,
    )
    docs = splitter.create_documents([text])
    for d in docs:
        a = d.metadata["start_index"]
        b = a + len(d.page_content)
        hit = [o for o in offsets if o[0] < b and o[1] > a]
        d.metadata["t0"], d.metadata["t1"] = hit[0][2], max(o[3] for o in hit)
    return docs


def overlaps(doc, spans):
    return any(doc.metadata["t0"] < end and doc.metadata["t1"] > start
               for start, end in spans)


def retrieval_scores(docs, spans):
    """hit: any relevant chunk retrieved. rr: 1/rank of the first one.
    precision: share of retrieved chunks that are relevant."""
    flags = [overlaps(d, spans) for d in docs]
    rr = next((1 / i for i, f in enumerate(flags, 1) if f), 0.0)
    return {"hit": float(any(flags)), "rr": rr,
            "precision": sum(flags) / len(flags) if flags else 0.0}


def judge(llm, prompt):
    reply = llm.invoke(prompt).content.strip().upper()
    match = re.search(r"\b(YES|NO)\b", reply)
    return None if match is None else float(match.group(1) == "YES")


def mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.mean(values), 3) if values else ""


def run(args):
    with open(args.testset, encoding="utf-8") as f:
        testset = json.load(f)

    embeddings = OllamaEmbeddings(model=args.embed_model, base_url=BASE_URL)
    llm = ChatOllama(model=args.model, base_url=BASE_URL, temperature=0.2)
    judge_llm = ChatOllama(model=args.judge, base_url=BASE_URL, temperature=0)
    chain = create_stuff_documents_chain(llm, PROMPT)

    rows, index_times = [], []
    for video in testset:
        segments = fetch_segments(video["video_id"])
        chunks = build_chunks(segments, args.chunk_size, args.overlap)
        t = time.perf_counter()
        store = FAISS.from_documents(chunks, embeddings)
        index_times.append(time.perf_counter() - t)
        kwargs = {"k": args.k}
        if args.search == "mmr":
            kwargs["fetch_k"] = 5 * args.k
        retriever = store.as_retriever(search_type=args.search, search_kwargs=kwargs)
        print(f"{video['video_id']}: {len(chunks)} chunks")

        for q in video["questions"]:
            answerable = q.get("answerable", True)
            start = time.perf_counter()
            docs = retriever.invoke(q["question"])
            retrieval_s = time.perf_counter() - start
            parts, first_token_s = [], None
            for part in chain.stream({"input": q["question"], "context": docs}):
                if part and first_token_s is None:
                    first_token_s = time.perf_counter() - start
                parts.append(part)
            total_s = time.perf_counter() - start
            answer = "".join(parts).strip()
            refused = bool(REFUSAL.search(answer.replace("\u2019", "'")))
            context = "\n\n".join(d.page_content for d in docs)

            row = {"video_id": video["video_id"], "question": q["question"],
                   "answerable": answerable, "answer": answer,
                   "hit": None, "rr": None, "precision": None,
                   "correct": None, "faithful": None,
                   "false_refusal": None, "correct_refusal": None,
                   "retrieval_s": round(retrieval_s, 3),
                   "first_token_s": round(first_token_s, 3) if first_token_s else None,
                   "total_s": round(total_s, 3)}
            if answerable:
                row.update(retrieval_scores(docs, q["spans"]))
                row["false_refusal"] = float(refused)
                row["correct"] = 0.0 if refused else judge(judge_llm, CORRECT_PROMPT.format(
                    question=q["question"], reference=q["reference"], answer=answer))
                if not refused:
                    row["faithful"] = judge(judge_llm, FAITHFUL_PROMPT.format(
                        context=context, answer=answer))
            else:
                row["correct_refusal"] = float(refused)
            rows.append(row)
            print("  ", q["question"], "->", answer[:80].replace("\n", " "))

    if not rows:
        raise SystemExit("The test set has no questions.")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    detail = f"results_{args.name}_{stamp}.csv"
    with open(detail, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {"run": args.name, "time": stamp, "model": args.model, "judge": args.judge,
               "embed": args.embed_model, "chunk_size": args.chunk_size,
               "overlap": args.overlap, "k": args.k, "search": args.search,
               "questions": len(rows), "index_s": round(sum(index_times), 2)}
    for key in ["hit", "rr", "precision", "correct", "faithful", "false_refusal",
                "correct_refusal", "retrieval_s", "first_token_s", "total_s"]:
        summary[key] = mean(rows, key)
    new_file = not os.path.exists("summary.csv")
    with open("summary.csv", "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(summary)

    print()
    for key, value in summary.items():
        print(f"{key:16}{value}")
    print(f"\nPer-question results: {detail}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dump").add_argument("video_id")
    r = sub.add_parser("run")
    r.add_argument("testset")
    r.add_argument("--name", default="baseline")
    r.add_argument("--model", default="gemma3:1b")
    r.add_argument("--judge", default="gemma3:4b")
    r.add_argument("--embed-model", default="nomic-embed-text:latest")
    r.add_argument("--chunk-size", type=int, default=300)
    r.add_argument("--overlap", type=int, default=50)
    r.add_argument("--k", type=int, default=4)
    r.add_argument("--search", choices=["similarity", "mmr"], default="similarity")
    args = p.parse_args()

    if args.cmd == "dump":
        for text, start, _ in fetch_segments(args.video_id):
            print(f"{int(start):>6}s  {text}")
    else:
        run(args)


if __name__ == "__main__":
    main()
