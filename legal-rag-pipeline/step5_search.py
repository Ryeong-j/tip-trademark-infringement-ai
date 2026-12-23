"""step5: 앙상블 출력으로 법리 쿼리 5개를 만들고 tbl_precedent에서 판례 청크를 하이브리드 검색합니다.

점수는 코사인 유사도에 HML 일치 1.2배, 절차 나열 위주 본문 0.5배를 곱하고, 법리·본문을 4:6으로 가져와 상위 50건을 남깁니다.
입력: 앙상블 출력 딕셔너리 (__main__에는 시연용 예시 사건), tbl_precedent
출력: step5_search.json (results, target_hml, used_queries)
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import AzureOpenAI
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

# ===== 설정 =====
OUTPUT_FILE = "step5_search.json"
TABLE_NAME = "tbl_precedent"
DATABASE_URL = os.getenv("DATABASE_URL")

# 쿼리 생성용 Azure OpenAI
GPT_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
GPT_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o")
GPT_API_VERSION = "2024-10-21"

# 쿼리 임베딩용 Azure OpenAI (AZURE_EMBEDDING_ENDPOINT는 리소스 주소)
EMBEDDING_ENDPOINT = os.getenv("AZURE_EMBEDDING_ENDPOINT")
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME", "text-embedding-3-large")
EMBEDDING_API_VERSION = "2023-05-15"

# 검색 기준
LEGAL_RATIO = 0.4               # 쿼리마다 가져올 청크 중 법리 비율 (나머지는 본문)
PER_QUERY_LIMIT = 20            # 쿼리마다 가져올 청크 수
TOP_K = 50                      # 중복 제거 후 남길 청크 수
HML_HIGH = 0.8                  # 유사도 점수 → HML: 이 값 이상이면 H
HML_MID = 0.4                   # 이 값 이상이면 M, 미만이면 L


class TrademarkSituationalSearch:
    def __init__(self, table_name: str = TABLE_NAME):
        self.table_name = table_name
        self.gpt_client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=GPT_API_VERSION,
            azure_endpoint=GPT_ENDPOINT
        )
        self.gpt_deployment = GPT_DEPLOYMENT

        self.embedding_client = AzureOpenAI(
            api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
            api_version=EMBEDDING_API_VERSION,
            azure_endpoint=EMBEDDING_ENDPOINT
        )
        self.embedding_deployment = EMBEDDING_DEPLOYMENT

        engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        self.Session = sessionmaker(bind=engine)

    def _score_to_hml(self, scores: Dict[str, float]) -> str:
        """calibrated_scores를 기반으로 타겟 HML 패턴 생성 (C-V-P 순서)"""
        def to_l(v):
            return 'H' if v >= HML_HIGH else ('M' if v >= HML_MID else 'L')
        # conceptual 또는 semantic 키 중 존재하는 것을 사용
        c_score = scores.get('conceptual') if scores.get('conceptual') is not None else scores.get('semantic', 0)
        return f"{to_l(c_score)}{to_l(scores.get('visual', 0))}{to_l(scores.get('phonetic', 0))}"

    def get_embedding(self, text_input: str) -> Optional[List[float]]:
        try:
            response = self.embedding_client.embeddings.create(input=text_input, model=self.embedding_deployment)
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"❌ 임베딩 실패: {e}")
            return None

    def generate_professional_queries(self, data: Dict[str, Any]) -> List[str]:
        """상표명과 수치를 쓰지 않고 구도적 특징과 법리 쟁점만으로 검색 쿼리 5개를 만든다."""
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

    def hybrid_search(self, input_data: Dict[str, Any], legal_ratio: float = LEGAL_RATIO):
        session = self.Session()
        queries = self.generate_professional_queries(input_data)
        target_hml = self._score_to_hml(input_data.get('calibrated_scores', {}))

        all_results = []
        # 중복을 없앤 뒤에도 TOP_K건이 남도록 쿼리마다 PER_QUERY_LIMIT건을 가져온다
        l_limit, f_limit = int(PER_QUERY_LIMIT * legal_ratio), PER_QUERY_LIMIT - int(PER_QUERY_LIMIT * legal_ratio)

        for q_text in queries:
            q_vec = self.get_embedding(q_text)
            if not q_vec:
                continue

            # 법리: 유사도 × HML 일치 1.2배 / 본문: 여기에 판결·선고·법조문 나열 위주면 0.5배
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
        return {"results": sorted_res[:TOP_K], "target_hml": target_hml, "used_queries": queries}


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
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=4)
    print(f"✅ 검색 완료. 상표명 '{full_log_input['mark_name']}' 배제 및 법리 최적화 수행.")
