import csv
import json
import time
from pathlib import Path
from urllib import error, request


def _find_questions_csv() -> Path:
    candidates = [
        Path("test_questions.csv"),
        Path("test_questions - test_questions.csv"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    for p in Path(".").glob("test_questions*.csv"):
        return p
    raise FileNotFoundError("Could not find test_questions*.csv in project folder.")


def _load_questions(csv_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            q_id = str(row.get("id") or row.get("ID") or idx).strip()
            question = str(row.get("question") or row.get("Question") or "").strip()
            if question:
                rows.append({"id": q_id, "question": question})
    return rows


def _call_ask(base_url: str, question: str, timeout: int = 60) -> tuple[int, dict]:
    url = f"{base_url.rstrip('/')}/ask"
    body = json.dumps({"question": question}).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"error": raw}
        return e.code, parsed


def _format_citations(citations: list[dict]) -> str:
    formatted = []
    for c in citations or []:
        doc_id = str(c.get("doc_id", "")).strip()
        section = str(c.get("section", "")).strip()
        if doc_id and section:
            formatted.append(f"{doc_id}#{section}")
        elif doc_id:
            formatted.append(doc_id)
    return ";".join(formatted)


def run_evaluation(base_url: str = "http://localhost:8000", output_csv: str = "results.csv", delay_sec: float = 1.5) -> None:
    q_path = _find_questions_csv()
    questions = _load_questions(q_path)
    out_path = Path(output_csv)

    fieldnames = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
    records: list[dict[str, str]] = []

    for item in questions:
        q_id = item["id"]
        question = item["question"]
        status_code, payload = _call_ask(base_url, question)

        if status_code != 200:
            records.append({
                "id": q_id,
                "question": question,
                "answered": "false",
                "answer": f"HTTP {status_code}: {payload.get('error', payload)}",
                "citations": "",
                "outcome": "incorrect",
                "notes": f"Request failed with HTTP {status_code}",
            })
        else:
            answered_bool = bool(payload.get("answered", False))
            answer_text = str(payload.get("answer", "")).strip()
            citations_str = _format_citations(payload.get("citations", []))
            records.append({
                "id": q_id,
                "question": question,
                "answered": "true" if answered_bool else "false",
                "answer": answer_text,
                "citations": citations_str,
                "outcome": "correct_refusal" if not answered_bool else "TODO_REVIEW",
                "notes": "" if not answered_bool else "Review answer accuracy and exact policy quotes",
            })

        print(f"[{q_id}] status={status_code} answered={records[-1]['answered']} citations={records[-1]['citations']}")
        time.sleep(delay_sec)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved {len(records)} rows to {out_path.resolve()}")


if __name__ == "__main__":
    run_evaluation()