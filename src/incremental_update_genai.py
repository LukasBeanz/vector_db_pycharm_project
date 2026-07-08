"""실습문제4 — membership 인덱스에 환불교환정책.pdf를 증분 추가하고 검색이 되는지 확인합니다."""

from langchain_community.vectorstores import FAISS

from common import FAISS_DIR, get_embeddings, load_and_chunk, print_documents

MEMBERSHIP_DIR = FAISS_DIR / "membership"


def main() -> None:
    index_file = MEMBERSHIP_DIR / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            "멤버십 인덱스가 없습니다. 먼저 실습문제1(build_index_genai.py)을 실행하세요."
        )

    emb = get_embeddings()
    vs = FAISS.load_local(str(MEMBERSHIP_DIR), emb, allow_dangerous_deserialization=True)
    print(f"기존 인덱스 로드 완료: {MEMBERSHIP_DIR}")

    # 증분 전 검색 — 환불 내용이 아직 없어야 합니다
    query = "환불 신청 방법"
    before = vs.similarity_search(query, k=2)
    print_documents("증분 전 검색 (환불 내용 없음)", before)

    # 환불교환정책.pdf 추가
    new_chunks = load_and_chunk(["환불교환정책.pdf"])
    print(f"\n추가할 청크 개수: {len(new_chunks)}")
    vs.add_documents(new_chunks)
    vs.save_local(str(MEMBERSHIP_DIR))
    print(f"증분 업데이트 저장 완료: {MEMBERSHIP_DIR}")

    # 증분 후 검색 — 환불 내용이 나와야 합니다
    after = vs.similarity_search(query, k=2)
    print_documents("증분 후 검색 (환불교환정책 추가됨)", after)

    # 기존 멤버십 내용도 유지되는지 확인
    keep = vs.similarity_search("VIP 적립률", k=1)
    print_documents("기존 멤버십 내용 유지 확인", keep)


if __name__ == "__main__":
    main()
