import json
import numpy as np
import requests
import time
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
from dotenv import load_dotenv
import os

load_dotenv()

class CloudChunkEmbedder:
    def __init__(self, min_size=300, max_size=1000, hard_limit=1300, threshold=0.6, window_size=2):
        # [핵심] .env에서 가져온 전체 경로를 self.url에 저장
        self.url = os.getenv("AZURE_EMBEDDING_ENDPOINT")
        self.api_key = os.getenv("AZURE_EMBEDDING_API_KEY")
        
        # [수정] 헤더 규격 확인 (Azure OpenAI 전용 api-key)
        self.headers = {
            "Content-Type": "application/json", 
            "api-key": self.api_key
        }
        
        self.min_size = min_size
        self.max_size = max_size
        self.hard_limit = hard_limit
        self.threshold = threshold
        self.window_size = window_size

    def _get_single_batch_embedding(self, batch: List[str], batch_idx: int, attempt_limit=10) -> Optional[List]:
        for attempt in range(attempt_limit):
            try:
                payload = {"input": batch}
                # [수정] self.api_url을 self.url로 변경 (오타 수정)
                response = requests.post(
                    self.url, 
                    headers=self.headers, 
                    json=payload, 
                    timeout=180
                )
                
                if response.status_code == 200:
                    res = response.json()
                    if isinstance(res, dict) and 'data' in res:
                        embeddings = [item['embedding'] for item in res['data']]
                        # 3072차원인지 최종 검증
                        if len(embeddings) > 0 and len(embeddings[0]) == 3072:
                            return embeddings
                
                # 에러 발생 시 서버 응답 내용 출력 (디버깅용)
                print(f"\n❌ [배치 {batch_idx}] 서버 에러({response.status_code}): {response.text[:200]}")
            except Exception as e:
                print(f"\n⚠️ [배치 {batch_idx}] API 오류: {str(e)[:100]} (시도 {attempt+1})")
            
            time.sleep(min((attempt + 1) * 2, 10))
        return None

    def embed_chunks(self, chunks: List[Dict], batch_size: int = 16) -> Tuple[np.ndarray, List[Dict]]:
        # 1. 텍스트 증강 및 메타데이터 정제 (DB 스키마 tbl_precedent_2 최적화)
        enriched_texts = []
        final_metadata_list = []
        
        for c in chunks:
            m = c.get('metadata', {})
            
            # [냉정적 수정] DB 컬럼명에 맞춰 데이터 매핑 (issue_type 제거, similarity_pattern -> hml_pattern)
            clean_meta = {
                "chunk_id": c['chunk_id'],
                "case_id": m.get('case_id', 'unknown'),
                "file_name": m.get('file_name', 'unknown.pdf'),
                "start_page": str(m.get('start_page', '1')),
                "chunk_index": m.get('chunk_index', 0),
                "topic": m.get('topic', '본문'),
                "hml_pattern": m.get('similarity_pattern', 'LLL'), # 이름 변경 반영
                "ruling_history": m.get('ruling_history', []),
                "text": c['text'] # DB의 content 컬럼용
            }
            
            # 검색 품질 향상을 위한 태그 결합 (불필요한 issue_type 제거)
            tag = f"{clean_meta['case_id']} {clean_meta['topic']} {clean_meta['hml_pattern']}"
            enriched_texts.append(f"{tag} | {clean_meta['text']}")
            final_metadata_list.append(clean_meta)
            
        all_embeddings = []
        print(f"\n🚀 Azure Foundry: text-embedding-3-large (3072차원) 추출 시작")
        
        # 2. 배치 처리
        for i in tqdm(range(0, len(enriched_texts), batch_size), desc="임베딩 진행률"):
            batch = enriched_texts[i : i + batch_size]
            res = self._get_single_batch_embedding(batch, i // batch_size)
            if res:
                all_embeddings.extend(res)
            else:
                raise RuntimeError(f"❌ 배치 {i//batch_size} 추출 실패. API 상태를 확인하세요.")
            
            time.sleep(0.1)

        return np.array(all_embeddings, dtype=np.float32), final_metadata_list

def run_step3_cloud(input_file='step2_semantic_chunking_final.json', output_npz='step3_embedding_final.npz'):
    if not os.path.exists(input_file):
        print(f"❌ 입력 파일({input_file})이 없습니다.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    embedder = CloudChunkEmbedder()
    try:
        # [핵심] 벡터와 정제된 메타데이터를 한 번에 추출
        embeddings, metadata = embedder.embed_chunks(chunks, batch_size=16)

        # 3. 통합 결과 저장 (벡터 + 9개 컬럼 메타데이터)
        np.savez_compressed(output_npz, embeddings=embeddings, metadata=metadata)

        print(f"\n✨ 추출 및 패키징 완료: {output_npz}")
        print(f"📊 최종 데이터 형태: {embeddings.shape} (청크 수, 3072차원)")
        print(f"📢 이제 Step 4 코드를 실행하여 tbl_precedent_2에 적재할 수 있습니다.")
        
    except Exception as e:
        print(f"\n🛑 추출 중 오류 발생: {e}")

if __name__ == "__main__":
    run_step3_cloud()