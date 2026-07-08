"""실습문제1 — 멤버십정책.pdf를 청킹·임베딩하여 FAISS 인덱스를 생성하고 저장합니다."""

from langchain_community.vectorstores import FAISS

from common import FAISS_DIR, get_embeddings, load_and_chunk

MEMBERSHIP_DIR = FAISS_DIR / "membership"  # 멤버십 전용 FAISS 인덱스 저장 경로입니다.


def main() -> None:
    emb = get_embeddings()
    chunks = load_and_chunk(["멤버십정책.pdf"])
    print(f"청크 개수: {len(chunks)}")
    vs = FAISS.from_documents(chunks, emb)
    MEMBERSHIP_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(MEMBERSHIP_DIR))
    print(f"FAISS 인덱스 저장 완료: {MEMBERSHIP_DIR}")
    print("생성된 파일: index.faiss, index.pkl")


if __name__ == "__main__":
    main()
