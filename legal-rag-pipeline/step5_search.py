import os
import json
import logging
from typing import List, Dict, Any
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from openai import AzureOpenAI
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

class TrademarkSituationalSearch:
    def __init__(self, table_name: str = "tbl_precedent"):
        self.table_name = table_name
        self.gpt_client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version="2024-10-21",
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
        )
        self.gpt_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o")
        
        self.embedding_client = AzureOpenAI(
            api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
            api_version="2023-05-15",
            azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT")
        )
        self.embedding_deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME", "text-embedding-3-large")
        
        engine = create_engine(os.getenv("DATABASE_URL"), pool_pre_ping=True)
        self.Session = sessionmaker(bind=engine)

    def _score_to_hml(self, scores: Dict[str, float]) -> str:
        """calibrated_scores를 기반으로 타겟 HML 패턴 생성 (C-V-P 순서)"""
        def to_l(v): return 'H' if v >= 0.8 else ('M' if v >= 0.4 else 'L')
        # conceptual 또는 semantic 키 중 존재하는 것을 유연하게 사용
        c_score = scores.get('conceptual') if scores.get('conceptual') is not None else scores.get('semantic', 0)
        return f"{to_l(c_score)}{to_l(scores.get('visual', 0))}{to_l(scores.get('phonetic', 0))}"

    def get_embedding(self, text_input: str) -> List[float]:
        try:
            response = self.embedding_client.embeddings.create(input=text_input, model=self.embedding_deployment)
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"❌ 임베딩 실패: {e}"); return None

    def generate_professional_queries(self, data: Dict[str, Any]) -> List[str]:
        """[비판적 수정] 상표명 노출을 엄격히 금지하고 구도적 특징만으로 쿼리 생성"""
        forbidden_word = data.get('mark_name', '')
        system_prompt = f"대한민국 상표 변리사로서, 특정 브랜드명('{forbidden_word}')을 직접 언급하지 않고 '도형 구성의 상황적 유사성'과 '법리적 쟁점'만을 타겟팅하는 전문 쿼리를 생성하십시오."
        
        user_prompt = f"""
### [분석 대상 데이터]
- 분석 대상 상표명: {forbidden_word} (※ 쿼리에 절대 포함 금지)
- 지정 상품: {data.get('goods')}
- 시각적 상세 묘사: {data.get('visual_description')}
- 요소별 가중치(V/P/C): {data.get('dynamic_weights')}
- 요소별 유사도 점수: {data.get('calibrated_scores')}

### [TASK]
업종명에 매몰되지 마십시오. 

**절대 엄수 지침:**
1. **상표명 배제**: 분석 대상 상표명('{forbidden_word}')을 쿼리 문장에 절대 포함하지 마십시오. 대신 '해당 문자 부분', '결합된 표장' 등으로 지칭하십시오.
2. **수치 배제**: '유사도 0.8' 혹은 '점수'와 같은 공학적 수치는 판례에 없으므로 절대 쿼리에 포함하지 마십시오.
3. **법리 언어 사용**: '지배적 인상', '요부 확정', '식별력의 우위', '외관의 창작적 기여' 등 판례법리 용어만 사용하십시오.
4. **상황 추상화**: 위 '시각적 묘사'의 구도적 특징을 법리적 충돌 상황으로 치환하여 5개 쿼리를 생성하십시오.
5. **대비 상황 설정(신규)**: 우리 표장의 특징과 '유사한 시각적 모티브'를 가진 선행 표장이 존재함을 전제로, 두 표장의 외관 결합 양식이 수요자에게 주는 '출처 혼동의 우려'를 쿼리에 포함하십시오.
6. **식별력 가중치 반영(신규)**: '요소별 가중치'를 참고하여, 가중치가 높은 요소(예: 도형)가 실질적인 '식별표지'로 기능하는 상황을 구체적 문장으로 묘사하십시오.

(JSON 형식: {{"queries": []}})
"""
        response = self.gpt_client.chat.completions.create(
            model=self.gpt_deployment,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content).get('queries', [])

    def hybrid_search(self, input_data: Dict[str, Any], legal_ratio: float = 0.4):
        session = self.Session()
        queries = self.generate_professional_queries(input_data)
        target_hml = self._score_to_hml(input_data.get('calibrated_scores', {}))
        
        all_results = []
        # 중복 제거 후 50개를 채우기 위해 쿼리당 한도 상향 (20개)
        l_limit, f_limit = int(20 * legal_ratio), 20 - int(20 * legal_ratio)

        for q_text in queries:
            q_vec = self.get_embedding(q_text)
            if not q_vec: continue

            search_sql = text(f"""
                (SELECT case_id, content, chunk_index, topic, hml_pattern, file_name, start_page, ruling_history,
                        (1 - (content_vec <=> CAST(:q_vec AS public.vector))) * (CASE WHEN hml_pattern = :target_hml THEN 1.2 ELSE 1.0 END) as score
                 FROM {self.table_name} WHERE topic = '법리' 
                 ORDER BY score DESC LIMIT :l_limit)
                UNION ALL
                (SELECT case_id, content, chunk_index, topic, hml_pattern, file_name, start_page, ruling_history,
                        (1 - (content_vec <=> CAST(:q_vec AS public.vector))) * (CASE WHEN hml_pattern = :target_hml THEN 1.2 ELSE 1.0 END) *
                        (CASE WHEN content ~ '대법원|판결|선고|제[0-9]+조' THEN 0.5 ELSE 1.0 END) as score
                 FROM {self.table_name} WHERE topic = '본문' 
                 ORDER BY score DESC LIMIT :f_limit)
            """)
            
            rows = session.execute(search_sql, {
                "q_vec": str(q_vec), "target_hml": target_hml, 
                "l_limit": l_limit, "f_limit": f_limit
            }).fetchall()
            
            for r in rows:
                all_results.append({**r._asdict(), "unique_key": f"{r.case_id}_{r.chunk_index}"})

        session.close()
        unique_results = {res["unique_key"]: res for res in all_results}.values()
        sorted_res = sorted(unique_results, key=lambda x: x['score'], reverse=True)
        return {"results": sorted_res[:50], "target_hml": target_hml, "used_queries": queries}

if __name__ == "__main__":
    searcher = TrademarkSituationalSearch()
    full_log_input = {
        "mark_name": "AURORA",
        "goods": "고급 손목시계",
        "visual_description": "황금색 나선형 도형이 문자 좌측에 배치됨. 기하학적 시계 바늘 형상.",
        "dynamic_weights": {"visual": 1.0, "phonetic": 0.4, "conceptual": 0.6},
        "calibrated_scores": {"visual": 0.88, "phonetic": 0.45, "conceptual": 0.32}
    }
    output = searcher.hybrid_search(full_log_input)
    with open("step5_search.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=4)
    print(f"✅ 검색 완료. 상표명 '{full_log_input['mark_name']}' 배제 및 법리 최적화 수행.")