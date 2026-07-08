"""실습문제5 — 파일명을 선택하여 해당 문서에서만 검색되도록 메타데이터 필터링을 적용합니다."""

from langchain_community.vectorstores import FAISS

from common import FAISS_DIR, get_embeddings

MEMBERSHIP_DIR = FAISS_DIR / "membership"

MENU = {
    "1": "멤버십정책.pdf",
    "2": "환불교환정책.pdf",
}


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
            "인덱스가 없습니다. 실습문제1 → 실습문제4 순서로 먼저 실행하세요."
        )

    emb = get_embeddings()
    vs = FAISS.load_local(str(MEMBERSHIP_DIR), emb, allow_dangerous_deserialization=True)
    print(f"인덱스 로드 완료: {MEMBERSHIP_DIR}")

    # 파일 선택 메뉴
    print("\n검색할 문서를 선택하세요:")
    for key, name in MENU.items():
        print(f"  {key}. {name}")

    choice = input("번호 입력: ").strip()
    if choice not in MENU:
        print("잘못된 번호입니다.")
        return

    target_source = MENU[choice]
    print(f"\n선택한 문서: {target_source}")

    question = input("검색 질문을 입력하세요: ").strip()
    if not question:
        print("질문이 비어 있습니다.")
        return

    # 충분히 검색한 뒤 선택한 파일명으로 필터링
    candidates = vs.similarity_search(question, k=20)
    filtered = [doc for doc in candidates if doc.metadata.get("source") == target_source]

    print_with_metadata(
        f"'{target_source}' 에서만 검색 — 질문: {question}",
        filtered[:3],  # 최대 3개 출력
    )


if __name__ == "__main__":
    main()
