"""실습문제2 — 저장된 membership FAISS 인덱스를 로드하여 검색합니다. 새로 만들지 않고 로드만 합니다."""

from langchain_community.vectorstores import FAISS

from common import FAISS_DIR, get_embeddings, print_documents

MEMBERSHIP_DIR = FAISS_DIR / "membership"


def main() -> None:
    index_file = MEMBERSHIP_DIR / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            "멤버십 인덱스가 없습니다. 먼저 실습문제1(build_index_genai.py)을 실행하세요."
        )

    emb = get_embeddings()
    vs = FAISS.load_local(str(MEMBERSHIP_DIR), emb, allow_dangerous_deserialization=True)
    print(f"인덱스 로드 완료: {MEMBERSHIP_DIR}")

    question = "VIP 적립률"
    results = vs.similarity_search(question, k=1)
    print_documents(f"검색 질문: {question} (top-1)", results)


if __name__ == "__main__":
    main()
