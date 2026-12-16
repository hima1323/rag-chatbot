"""Command-line interface: ``ragchat index | ask | chat | eval``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ragchat.config import RAGConfig
from ragchat.pipeline import RAGPipeline

DEFAULT_INDEX = ".ragchat_index"


def _config_from_args(args: argparse.Namespace) -> RAGConfig:
    base = RAGConfig.neural() if getattr(args, "neural", False) else RAGConfig()
    for key in (
        "chunk_strategy",
        "chunk_size",
        "chunk_overlap",
        "embedder",
        "embedder_model",
        "mode",
        "fusion",
        "alpha",
        "top_k",
        "reranker",
        "reranker_model",
        "generator",
        "generator_model",
    ):
        value = getattr(args, key, None)
        if value is not None:
            setattr(base, key, value)
    return base


def _add_config_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("pipeline")
    g.add_argument(
        "--neural",
        action="store_true",
        help="use the neural preset (bge-small + cross-encoder + Qwen2.5-1.5B)",
    )
    g.add_argument("--chunk-strategy", choices=["fixed", "sentence", "recursive"])
    g.add_argument("--chunk-size", type=int)
    g.add_argument("--chunk-overlap", type=int)
    g.add_argument("--embedder", choices=["auto", "wordllama", "lsa", "sentence-transformers"])
    g.add_argument("--embedder-model")
    g.add_argument("--mode", choices=["bm25", "dense", "hybrid"])
    g.add_argument("--fusion", choices=["rrf", "weighted"])
    g.add_argument("--alpha", type=float)
    g.add_argument("--top-k", type=int)
    g.add_argument("--reranker", choices=["none", "sentence", "lexical", "cross-encoder", "auto"])
    g.add_argument("--reranker-model")
    g.add_argument("--generator", choices=["extractive", "ollama", "hf", "auto"])
    g.add_argument("--generator-model")


def _print_answer(ans: object, show_sources: bool = True) -> None:
    from ragchat.pipeline import Answer

    assert isinstance(ans, Answer)
    print(ans.text)
    if show_sources and ans.cited:
        print("\nSources:")
        for i in ans.cited:
            rc = ans.contexts[i - 1]
            print(f"  [{i}] {rc.chunk.citation}")


def cmd_index(args: argparse.Namespace) -> int:
    pipe = RAGPipeline(_config_from_args(args)).index_paths(args.paths)
    out = pipe.save(args.index)
    print(
        f"Indexed {len(pipe.documents)} documents, {len(pipe.pages)} pages, "
        f"{len(pipe.chunks)} chunks with {pipe.embedder.name} → {out}"
    )
    return 0


def _load(args: argparse.Namespace) -> RAGPipeline:
    if not Path(args.index, "config.json").exists():
        sys.exit(f"No index at {args.index}. Run `ragchat index <files>` first.")
    return RAGPipeline.load(args.index)


def cmd_ask(args: argparse.Namespace) -> int:
    pipe = _load(args)
    ans = pipe.ask(args.question)
    if args.json:
        print(
            json.dumps(
                {
                    "answer": ans.text,
                    "sources": [
                        {
                            "n": i,
                            "doc": ans.contexts[i - 1].chunk.doc_id,
                            "pages": list(ans.contexts[i - 1].chunk.pages),
                        }
                        for i in ans.cited
                    ],
                },
                indent=2,
            )
        )
    else:
        _print_answer(ans)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    pipe = _load(args)
    history: list[tuple[str, str]] = []
    print(f"Chatting over {', '.join(pipe.documents)}. Empty line to quit.")
    while True:
        try:
            q = input("\nYou: ").strip()
        except EOFError:
            break
        if not q:
            break
        ans = pipe.ask(q, history)
        print("\nAssistant: ", end="")
        _print_answer(ans)
        history.append((q, ans.text))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from ragchat.experiments import main as run_experiments

    return run_experiments(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragchat", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="index PDFs / text files (directories are searched)")
    p.add_argument("paths", nargs="+")
    p.add_argument("--index", default=DEFAULT_INDEX)
    _add_config_args(p)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive chat in the terminal")
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="run the evaluation suite and write results")
    p.add_argument("--docs", default="data/sample_docs")
    p.add_argument("--qa", nargs="+", default=["eval/qa.jsonl", "eval/qa_paraphrase.jsonl"])
    p.add_argument("--out", default="eval/results")
    p.add_argument("--suite", choices=["offline", "neural", "all"], default="offline")
    p.add_argument("--nli", action="store_true", help="judge faithfulness with an NLI model")
    p.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    logging.getLogger("faiss").setLevel(logging.WARNING)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
