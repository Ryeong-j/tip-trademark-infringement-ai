"""step4: step3의 벡터와 메타데이터를 PostgreSQL(pgvector)의 tbl_precedent 테이블에 적재합니다.

입력: step3_embedding.npz, 환경변수 DATABASE_URL
출력: tbl_precedent 행 (pgvector 확장과 테이블이 없으면 만든 뒤 적재)
"""
import os
import traceback

import numpy as np
from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, Integer, String, Text, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
from tqdm import tqdm

load_dotenv()

# ===== 설정 =====
NPZ_FILE = 'step3_embedding.npz'
DATABASE_URL = os.getenv("DATABASE_URL")
TABLE_NAME = 'tbl_precedent'
EMBEDDING_DIM = 3072            # text-embedding-3-large
COMMIT_BATCH_SIZE = 50          # 이 건수마다 커밋

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(bind=engine)
Base = declarative_base()


class LegalPrecedent(Base):
    """tbl_precedent 스키마. reg_date는 DB의 DEFAULT CURRENT_TIMESTAMP로 채워진다."""
    __tablename__ = TABLE_NAME

    precedent_no = Column(Integer, primary_key=True, autoincrement=True)
    file_name = Column(Text, nullable=False)
    case_id = Column(String(100), nullable=False)
    start_page = Column(String(10), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    content_vec = Column(Vector(EMBEDDING_DIM), nullable=False)
    topic = Column(Text)
    hml_pattern = Column(Text)
    ruling_history = Column(Text)


def upload_to_db(npz_file: str = NPZ_FILE, batch_size: int = COMMIT_BATCH_SIZE):
    """step3의 npz를 읽어 tbl_precedent에 적재"""
    if not os.path.exists(npz_file):
        print(f"❌ {npz_file} 파일이 없습니다. Step 3를 먼저 실행하세요.")
        return

    data = np.load(npz_file, allow_pickle=True)
    embeddings = data['embeddings']
    metadatas = data['metadata']

    session = Session()
    try:
        # pgvector 확장과 테이블이 없으면 만든다
        session.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        Base.metadata.create_all(engine)
        session.commit()

        print(f"🚀 총 {len(metadatas)}개 청크 적재 시작...")

        for i in tqdm(range(len(metadatas)), desc="Database Upsert"):
            meta = metadatas[i]

            # 리스트인 ruling_history는 문자열로 바꿔 저장
            history = meta.get('ruling_history', [])
            history_str = ", ".join(history) if isinstance(history, list) else str(history)

            new_chunk = LegalPrecedent(
                file_name=meta.get('file_name'),
                case_id=meta.get('case_id'),
                start_page=str(meta.get('start_page')),
                chunk_index=meta.get('chunk_index'),
                content=meta.get('text'),            # 청크 text → DB의 content
                content_vec=embeddings[i].tolist(),
                topic=meta.get('topic'),
                hml_pattern=meta.get('hml_pattern'),
                ruling_history=history_str
            )

            session.add(new_chunk)

            if (i + 1) % batch_size == 0:
                session.commit()

        session.commit()
        print(f"✨ 최종 완료! {len(metadatas)}개 데이터가 tbl_precedent에 성공적으로 적재되었습니다.")

    except Exception:
        session.rollback()
        traceback.print_exc()
    finally:
        session.close()


if __name__ == "__main__":
    upload_to_db()
