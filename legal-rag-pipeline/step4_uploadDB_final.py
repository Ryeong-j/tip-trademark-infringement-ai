import os
import numpy as np
import traceback
from sqlalchemy import create_engine, Column, Integer, Text, String, DateTime, text
from sqlalchemy.orm import sessionmaker, declarative_base
from pgvector.sqlalchemy import Vector
from tqdm import tqdm
from dotenv import load_dotenv

# 1. 설정 및 DB 연결
load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"), pool_pre_ping=True)
Session = sessionmaker(bind=engine)
Base = declarative_base()

# 2. 테이블 정의 (tbl_precedent 스키마 일치)
class LegalPrecedent(Base):
    __tablename__ = 'tbl_precedent'
    
    precedent_no = Column(Integer, primary_key=True, autoincrement=True)
    file_name = Column(Text, nullable=False)
    case_id = Column(String(100), nullable=False)
    start_page = Column(String(10), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    content_vec = Column(Vector(3072), nullable=False) # text-embedding-3-large
    topic = Column(Text)
    hml_pattern = Column(Text)
    ruling_history = Column(Text)
    # reg_date는 DB에서 DEFAULT CURRENT_TIMESTAMP로 자동 처리됨

def upload_to_final_db(npz_file: str = 'step3_embedding_final.npz', batch_size: int = 50):
    """Step 3의 통합 팩을 읽어 tbl_precedent에 적재"""
    if not os.path.exists(npz_file):
        print(f"❌ {npz_file} 파일이 없습니다. Step 3를 먼저 실행하세요.")
        return

    # 데이터 로드
    data = np.load(npz_file, allow_pickle=True)
    embeddings = data['embeddings']
    metadatas = data['metadata']

    session = Session()
    try:
        # pgvector 확장 및 테이블 생성 확인
        session.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        Base.metadata.create_all(engine)
        session.commit()
        
        print(f"🚀 총 {len(metadatas)}개 청크 적재 시작...")
        
        for i in tqdm(range(len(metadatas)), desc="Database Upsert"):
            meta = metadatas[i]
            
            # 리스트인 ruling_history를 DB 저장을 위해 문자열로 변환
            history = meta.get('ruling_history', [])
            history_str = ", ".join(history) if isinstance(history, list) else str(history)

            new_chunk = LegalPrecedent(
                file_name=meta.get('file_name'),
                case_id=meta.get('case_id'),
                start_page=str(meta.get('start_page')),
                chunk_index=meta.get('chunk_index'),
                content=meta.get('text'),            # JSON의 text -> DB의 content
                content_vec=embeddings[i].tolist(),  # NPZ의 벡터
                topic=meta.get('topic'),
                hml_pattern=meta.get('hml_pattern'), # Step 3에서 이미 매핑된 필드명
                ruling_history=history_str
            )
            
            session.add(new_chunk)

            # 배치 커밋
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
    upload_to_final_db()