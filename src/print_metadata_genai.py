"""실습문제3 — 검색 결과에 문서파일명과 페이지 정보를 함께 출력합니다."""

from langchain_community.vectorstores import FAISS

from common import FAISS_DIR, get_embeddings

MEMBERSHIP_DIR = FAISS_DIR / "membership"


def print_with_metadata(title: str, docs: list) -> None:
    print(f"\n[{title}]")
    if not docs:
        print("검색 결과가 없습니다.")
        return
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "알 수 없음")
        page = doc.metadata.get("page", "알 수 없음")
        content = doc.page_content.replace("\n", " ")[:160]
        print(f"{i}. 문서파일명={source}, 페이지={page}")
        print(f"   {content}...")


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
    results = vs.similarity_search(question, k=3)
    print_with_metadata(f"검색 질문: {question} — 메타데이터 포함 출력", results)


if __name__ == "__main__":
    main()
