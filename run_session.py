"""終端機練習。用法（在專案根目錄）：uv run python run_session.py [題數]"""
import sys

from interview_agent import evaluator, interviewer, kb


def main(rounds: int = 3) -> None:
    chunks = kb.load_chunks()
    vectors = kb.build_index(chunks)
    by_id = {c.id: c for c in chunks}
    asked: list[str] = []

    for i in range(rounds):
        hint = chunks[i % len(chunks)].title  # 這週先輪流問每個段落，之後改成依記憶挑
        q, check = interviewer.ask_question(hint, chunks, vectors, asked=asked)
        asked.append(q.question)

        print(f"\n===== 第 {i + 1} 題 =====")
        print(f"面試官：{q.question}")
        basis = "、".join(q.cited_chunk_ids) if q.cited_chunk_ids else "一般題，沒有對應的備審資料"
        print(f"（依據：{basis}）")
        if not check["ok"]:
            print(f"（引用檢查沒通過，不存在的段落：{check['invalid_ids'] or '無'}，已標成一般題）")

        answer = input("你的回答（直接按 Enter 跳過）：")
        if evaluator.is_blank_answer(answer):
            print("沒有實際回答，這題不評分。")
            continue

        score = evaluator.evaluate(q, answer, by_id)
        print(
            f"具體 {score.specificity}　切題 {score.relevance}　條理 {score.structure}　"
            f"平均 {score.average()}"
        )
        print(f"理由：{score.reason}")
        print(f"建議：{score.suggestion}")

    print("\n每次呼叫的紀錄在 traces/run.jsonl")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
