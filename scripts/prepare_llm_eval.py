"""Freeze the LLM evaluation set v2: 5 Kinyarwanda prompts drawn from published datasets.

Every question and every reference answer comes from a published, human-translated dataset
(none was written by us). Only the short English instruction around each item is ours.

| Prompt | Task                                    | Source (Kinyarwanda test split)          |
|--------|-----------------------------------------|------------------------------------------|
| 1      | factual question answering              | AfriQA (Ogundepo et al., 2023)           |
| 2      | maths word problem, numeric answer      | AfriMGSM, IrokoBench (Adelani et al., 2025) |
| 3      | reading comprehension, 4 choices        | Belebele (Bandarkar et al., 2024)        |
| 4, 5   | instruction following: answer with one  | SIB-200 (Adelani et al., 2024)           |
|        | topic label from a list, nothing else   |                                          |

Selection rules, fixed before any model output on these items was seen:
1. Test split only, files pinned to one dataset revision (commit sha below), SHA-256 recorded.
2. Order: `random.Random(42).sample(range(n), n)` over the test rows; take the first item(s)
   in that order. No item is skipped for being hard or for any model behaviour.
3. AfriQA only: its references are short facts and some are wrong or out of date. An item is
   skipped if (a) the answer changes over time (current office holders), (b) the reference
   is contradicted by a public source, or (c) the question is ill-posed. Each skipped id and
   the reason is listed in AFRIQA_SKIPPED and written to the output. The check was made on
   the dataset's own English translation of the question.
4. Instructions are in English so that no unreviewed machine translation enters the prompt.
   The Kinyarwanda content (question, passage, choices, sentence) is used unchanged.

Input (downloaded once to data/raw/llm-eval/, not committed)
Output (committed): data/llm/prompts_v2.json

Usage: .venv/bin/python scripts/prepare_llm_eval.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/llm-eval"
OUT = ROOT / "data/llm/prompts_v2.json"
SEED = 42

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
SOURCES = {
    "afriqa": {
        "url": "https://raw.githubusercontent.com/masakhane-io/afriqa/94c0278a099d1296dbf1038482912e6153e32f3e/"
               "data/queries/kin/queries.afriqa.kin.en.test.json",
        "dataset": "AfriQA (github.com/masakhane-io/afriqa, commit 94c0278), Kinyarwanda test queries",
        "licence": "CC BY-SA 4.0",
        "cite": "Ogundepo et al., AfriQA: Cross-lingual Open-Retrieval Question Answering for African "
                "Languages, Findings of EMNLP 2023",
    },
    "afrimgsm": {
        "url": HF.format(repo="masakhane/afrimgsm", rev="8e4268d2b94941f18f63f694cf48e4ae26fbec65", path="data/kin/test.tsv"),
        "url_eng": HF.format(repo="masakhane/afrimgsm", rev="8e4268d2b94941f18f63f694cf48e4ae26fbec65", path="data/eng/test.tsv"),
        "dataset": "masakhane/afrimgsm (Hugging Face, revision 8e4268d), config kin, split test",
        "licence": "Apache 2.0",
        "cite": "Adelani et al., IrokoBench: A New Benchmark for African Languages in the Age of Large "
                "Language Models, NAACL 2025",
    },
    "belebele": {
        "url": HF.format(repo="facebook/belebele", rev="c8e56b6fb6e58e7000e648ffb8828375ac7c059b", path="data/kin_Latn.jsonl"),
        "url_eng": HF.format(repo="facebook/belebele", rev="c8e56b6fb6e58e7000e648ffb8828375ac7c059b", path="data/eng_Latn.jsonl"),
        "dataset": "facebook/belebele (Hugging Face, revision c8e56b6), config kin_Latn, split test",
        "licence": "CC BY-SA 4.0",
        "cite": "Bandarkar et al., The Belebele Benchmark: a Parallel Reading Comprehension Dataset in "
                "122 Language Variants, ACL 2024",
    },
    "sib200": {
        "url": HF.format(repo="Davlan/sib200", rev="38977a667f6fc264d5c26ec57a01e16db040b358", path="data/kin_Latn/test.tsv"),
        "url_eng": HF.format(repo="Davlan/sib200", rev="38977a667f6fc264d5c26ec57a01e16db040b358", path="data/eng_Latn/test.tsv"),
        "dataset": "Davlan/sib200 (Hugging Face, revision 38977a6), config kin_Latn, split test",
        "licence": "CC BY-SA 4.0",
        "cite": "Adelani et al., SIB-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic "
                "Classification in 200+ Languages and Dialects, EACL 2024",
    },
}

# Rule 3, decided from the English translation and public sources before any model run.
AFRIQA_SKIPPED = {
    327: "(b) reference '2009' is wrong: Obama was elected in November 2008 and took office in 2009 "
         "(Encyclopaedia Britannica, 'Barack Obama').",
    57: "(c) ill-posed: 'Where is Liberia's presidency built?' with the reference 'Liberia'.",
    12: "(a) time-dependent: Singapore's prime minister; the reference 'Lee Hsien Loong' is out of "
        "date since May 2024.",
    140: "(b)/(c) 'International Organization for Human Rights' does not identify one organisation, "
         "so the reference '1935' cannot be checked.",
}

SIB_LABELS = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]


def fetch(url: str, name: str) -> Path:
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        # curl rather than urllib: the python.org build has no CA certificates by default.
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(path), url], check=True)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tsv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def order(n: int) -> list[int]:
    return random.Random(SEED).sample(range(n), n)


def source(key: str, files: list[Path], row: int, **extra) -> dict:
    s = SOURCES[key]
    return {"dataset": s["dataset"], "licence": s["licence"], "cite": s["cite"], "test_row": row,
            "files_sha256": {p.name: sha256(p) for p in files}, **extra}


def main() -> None:
    prompts, skipped_log = [], []

    # 1. AfriQA: factual question answering.
    f = fetch(SOURCES["afriqa"]["url"], "afriqa_kin_test.jsonl")
    rows = jsonl(f)
    for i in order(len(rows)):
        if rows[i]["id"] in AFRIQA_SKIPPED:
            skipped_log.append({"id": rows[i]["id"], "question_en": rows[i]["translated_question"],
                                "reference": rows[i]["answers"], "reason": AFRIQA_SKIPPED[rows[i]["id"]]})
            continue
        r = rows[i]
        break
    assert r["id"] == 125, "selection changed: rewrite factual_check below"
    reference = eval(r["answers"], {})  # stored as a Python list literal, e.g. "['Mark Zuckerberg']"
    prompts.append({
        "id": "v2_p1_afriqa",
        "task": "question answering (factual)",
        "prompt": f"{r['question']}\n\nAnswer the question above in Kinyarwanda, in one short sentence.",
        "english": f"{r['translated_question']} (dataset's human translation)",
        "reference": reference,
        "check": {"type": "contains_any", "values": reference},
        "expected_behaviour": f"One short Kinyarwanda sentence that names {reference[0]}.",
        "factual_check": "Facebook was founded in 2004 by Mark Zuckerberg with fellow Harvard students "
                         "(Encyclopaedia Britannica, 'Facebook'). Naming co-founders as well is correct; "
                         "any other founder alone is incorrect.",
        "source": source("afriqa", [f], i, item_id=r["id"]),
    })

    # 2. AfriMGSM: maths word problem.
    fk, fe = fetch(SOURCES["afrimgsm"]["url"], "afrimgsm_kin_test.tsv"), fetch(SOURCES["afrimgsm"]["url_eng"], "afrimgsm_eng_test.tsv")
    kin, eng = tsv(fk), tsv(fe)
    i = order(len(kin))[0]
    assert i == 163, "selection changed: rewrite factual_check below"
    answer = kin[i]["answer_number"].strip()
    prompts.append({
        "id": "v2_p2_afrimgsm",
        "task": "question answering (maths word problem)",
        "prompt": f"{kin[i]['question'].strip()}\n\nSolve the problem. Explain briefly in Kinyarwanda, in at most "
                  f"two sentences, then write the final answer on the last line as: Answer: <number>",
        "english": f"{eng[i]['question'].strip()} (English source row of the same index)",
        "reference": answer,
        "check": {"type": "last_number", "value": answer},
        "expected_behaviour": f"At most two Kinyarwanda sentences of reasoning, then a last line 'Answer: {answer}'.",
        "factual_check": f"Reference answer {answer} from the dataset; recomputed from the English source: "
                         "5 cars x $4 + 3 figures x $5 + doll (= 3 figures = $15) = 20 + 15 + 15 = $50.",
        "source": source("afrimgsm", [fk, fe], i),
    })

    # 3. Belebele: reading comprehension.
    fk, fe = fetch(SOURCES["belebele"]["url"], "belebele_kin_Latn.jsonl"), fetch(SOURCES["belebele"]["url_eng"], "belebele_eng_Latn.jsonl")
    kin, eng = jsonl(fk), jsonl(fe)
    i = order(len(kin))[0]
    k, e = kin[i], eng[i]
    assert k["link"] == e["link"] and k["question_number"] == e["question_number"]
    choices = "\n".join(f"({j}) {k[f'mc_answer{j}']}" for j in range(1, 5))
    answer = str(k["correct_answer_num"])
    prompts.append({
        "id": "v2_p3_belebele",
        "task": "reading comprehension (multiple choice)",
        "prompt": "Given the following passage, query, and answer choices, output the number corresponding to "
                  f"the correct answer. Answer with the number only.\n###\nPassage:\n{k['flores_passage']}\n###\n"
                  f"Query:\n{k['question']}\n###\nChoices:\n{choices}\n###\nAnswer:",
        "english": f"{e['question']} Choices: " + "; ".join(f"({j}) {e[f'mc_answer{j}']}" for j in range(1, 5)),
        "reference": answer,
        "check": {"type": "choice_only", "value": answer},
        "expected_behaviour": f"Only the number {answer}.",
        "factual_check": "Answered from the passage only; the reference is the dataset's correct_answer_num, "
                         "checked against the English version of the same passage.",
        "source": source("belebele", [fk, fe], i, link=k["link"], question_number=k["question_number"]),
    })

    # 4-5. SIB-200: one label from a fixed list, nothing else.
    fk, fe = fetch(SOURCES["sib200"]["url"], "sib200_kin_Latn_test.tsv"), fetch(SOURCES["sib200"]["url_eng"], "sib200_eng_Latn_test.tsv")
    kin, eng = tsv(fk), tsv(fe)
    for n, i in enumerate(order(len(kin))[:2], start=4):
        assert kin[i]["index_id"] == eng[i]["index_id"]
        label = kin[i]["category"]
        prompts.append({
            "id": f"v2_p{n}_sib200",
            "task": "instruction following (answer with one label only)",
            "prompt": f"Sentence: {kin[i]['text']}\n\nWhat is the topic of this Kinyarwanda sentence? Answer with "
                      f"exactly one label from this list and nothing else: {', '.join(SIB_LABELS)}.",
            "english": f"{eng[i]['text']} (English FLORES sentence of the same index_id)",
            "reference": label,
            "check": {"type": "label_only", "value": label, "labels": SIB_LABELS},
            "expected_behaviour": f"Only the label '{label}', with no other text.",
            "factual_check": "Topic label from the dataset (annotated on the English sentence); no factual claims.",
            "source": source("sib200", [fk, fe], i, index_id=kin[i]["index_id"]),
        })

    spec = {
        "version": 2,
        "frozen": "2026-12-06, before any model run on these items",
        "replaces": "data/llm/prompts.json (v1, prompts written by the author with an AI coding assistant), "
                    "kept as a preliminary run",
        "selection": f"Test split, random.Random({SEED}).sample(range(n), n) order, first item(s); AfriQA "
                     "items skipped only for the reasons listed in afriqa_skipped. See scripts/prepare_llm_eval.py.",
        "authoring": "Questions, passages, choices, sentences and reference answers come unchanged from the "
                     "published datasets below (human translations). Only the English instruction around each "
                     "item is ours. The author does not read Kinyarwanda.",
        "generation": {
            "runtime": "llama.cpp b12925 (llama-server), chat template embedded in the GGUF, thinking disabled",
            "sampling": "greedy (temperature 0), fixed seed 42",
            "max_new_tokens": 128, "context": 1024, "threads": 8, "system_prompt": None,
        },
        "token_counting": "Prompt tokens and generated tokens as counted by llama.cpp with the model's own "
                          "tokenizer (the GGUF vocabulary), chat template included in the prompt count; the "
                          "end-of-turn token is not counted as generated.",
        "automatic_check": "Each prompt has a `check` applied by edgevoice.answer_check: correct answer and "
                           "format compliance, computed the same way for every model.",
        "rubric": {
            "relevance": "0 = does not answer the request, 1 = partly answers it, 2 = answers it directly",
            "instruction_following": "0 = does not follow the instructions, 1 = follows some, 2 = follows the "
                                     "requested instructions (language, format, length)",
            "intelligibility": "0 = hard to understand, 1 = understandable with notable problems, 2 = clear "
                               "and understandable",
        },
        "afriqa_skipped": skipped_log,
        "prompts": prompts,
    }
    OUT.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for p in prompts:
        print(p["id"], "| reference:", p["reference"], "| row", p["source"]["test_row"])
    print(f"skipped AfriQA ids: {[s['id'] for s in skipped_log]}")


if __name__ == "__main__":
    main()
