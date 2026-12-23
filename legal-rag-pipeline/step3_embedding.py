"""step3: step2 청크 앞에 사건번호·topic·HML 태그를 붙여 3072차원 벡터로 임베딩합니다.

입력: step2_semantic_chunking.json
출력: step3_embedding.npz (embeddings: 청크 벡터, metadata: tbl_precedent 컬럼에 맞춘 청크 정보)
"""
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# ===== 설정 =====
INPUT_FILE = 'step2_semantic_chunking.json'
OUTPUT_NPZ = 'step3_embedding.npz'

# 이 단계의 AZURE_EMBEDDING_ENDPOINT는 임베딩 요청 전체 URL
# (…/openai/deployments/<배포 이름>/embeddings?api-version=…)
EMBEDDING_URL = os.getenv("AZURE_EMBEDDING_ENDPOINT")
EMBEDDING_DIM = 3072            # text-embedding-3-large
BATCH_SIZE = 16                 # 요청 한 번에 보내는 청크 수
MAX_ATTEMPTS = 10               # 배치마다 최대 시도 횟수
REQUEST_TIMEOUT_SEC = 180
BATCH_INTERVAL_SEC = 0.1        # 배치 사이 대기


class CloudChunkEmbedder:
    def __init__(self):
        self.url = EMBEDDING_URL
        self.headers = {
            "Content-Type": "application/json",
            "api-key": os.getenv("AZURE_EMBEDDING_API_KEY")
        }

    def _get_single_batch_embedding(self, batch: List[str], batch_idx: int, attempt_limit=MAX_ATTEMPTS) -> Optional[List]:
        """배치 하나를 임베딩한다. 응답이 EMBEDDING_DIM 차원이 아니거나 실패하면 대기 시간을 늘려 다시 시도한다."""
        for attempt in range(attempt_limit):
            try:
                payload = {"input": batch}
                response = requests.post(
                    self.url,
                    headers=self.headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SEC
                )

                if response.status_code == 200:
                    res = response.json()
                    if isinstance(res, dict) and 'data' in res:
                        embeddings = [item['embedding'] for item in res['data']]
                        if len(embeddings) > 0 and len(embeddings[0]) == EMBEDDING_DIM:
                            return embeddings

                # 실패한 응답은 상태 코드와 본문 앞부분만 남긴다
                print(f"\n❌ [배치 {batch_idx}] 서버 에러({response.status_code}): {response.text[:200]}")
            except Exception as e:
                print(f"\n⚠️ [배치 {batch_idx}] API 오류: {str(e)[:100]} (시도 {attempt+1})")

            time.sleep(min((attempt + 1) * 2, 10))
        return None

    def embed_chunks(self, chunks: List[Dict], batch_size: int = BATCH_SIZE) -> Tuple[np.ndarray, List[Dict]]:
        # 1. tbl_precedent 컬럼에 맞춰 메타데이터를 정리하고, 검색용 태그를 붙인 텍스트를 만든다
        enriched_texts = []
        final_metadata_list = []

        for c in chunks:
            m = c.get('metadata', {})

            clean_meta = {
                "chunk_id": c['chunk_id'],
                "case_id": m.get('case_id', 'unknown'),
                "file_name": m.get('file_name', 'unknown.pdf'),
                "start_page": str(m.get('start_page', '1')),
                "chunk_index": m.get('chunk_index', 0),
                "topic": m.get('topic', '본문'),
                "hml_pattern": m.get('similarity_pattern', 'LLL'),  # step2의 similarity_pattern → DB의 hml_pattern
                "ruling_history": m.get('ruling_history', []),
                "text": c['text']  # DB의 content 컬럼
            }

            tag = f"{clean_meta['case_id']} {clean_meta['topic']} {clean_meta['hml_pattern']}"
            enriched_texts.append(f"{tag} | {clean_meta['text']}")
            final_metadata_list.append(clean_meta)

        all_embeddings = []
        print(f"\n🚀 Azure Foundry: text-embedding-3-large ({EMBEDDING_DIM}차원) 추출 시작")

        # 2. 배치 처리
        for i in tqdm(range(0, len(enriched_texts), batch_size), desc="임베딩 진행률"):
            batch = enriched_texts[i : i + batch_size]
            res = self._get_single_batch_embedding(batch, i // batch_size)
            if res:
                all_embeddings.extend(res)
            else:
                raise RuntimeError(f"❌ 배치 {i//batch_size} 추출 실패. API 상태를 확인하세요.")

            time.sleep(BATCH_INTERVAL_SEC)

        return np.array(all_embeddings, dtype=np.float32), final_metadata_list


def run_step3_embedding(input_file=INPUT_FILE, output_npz=OUTPUT_NPZ):
    if not os.path.exists(input_file):
        print(f"❌ 입력 파일({input_file})이 없습니다.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    embedder = CloudChunkEmbedder()
    try:
        embeddings, metadata = embedder.embed_chunks(chunks, batch_size=BATCH_SIZE)

        # 3. 벡터와 메타데이터(9개 컬럼)를 한 파일로 저장
        np.savez_compressed(output_npz, embeddings=embeddings, metadata=metadata)

        print(f"\n✨ 추출 및 패키징 완료: {output_npz}")
        print(f"📊 최종 데이터 형태: {embeddings.shape} (청크 수, {EMBEDDING_DIM}차원)")
        print("📢 이제 step4_upload_db.py로 tbl_precedent에 적재할 수 있습니다.")

    except Exception as e:
        print(f"\n🛑 추출 중 오류 발생: {e}")


if __name__ == "__main__":
    run_step3_embedding()
