import os
import json
import asyncio
import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

# 로그 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

# 1. 출력 구조 정의 (Pydantic)
class JudgeDecision(BaseModel):
    decision: str = Field(description="결정: 'approve', 'rewrite', 'web_search'")
    relevant_indices: List[int] = Field(description="적합한 판례의 인덱스 목록")
    reasoning: List[str] = Field(description="채택된 각 판례에 대한 구체적 법리 근거 (인덱스 목록과 순서 일치 필수)")
    feedback_or_query: str = Field(description="부적합 시 재검색 가이드 또는 웹 검색 키워드")

class Step6PrecedentJudge:
    def __init__(self):
        self.llm = AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_JUDGE_API_ENDPOINT"),
            api_key=os.getenv("AZURE_JUDGE_API_KEY"),
            deployment_name=os.getenv("AZURE_JUDGE_DEPLOYMENT_NAME", "gpt-4o"),
            api_version="2024-08-01-preview",
            temperature=0
        )
        self.structured_llm = self.llm.with_structured_output(JudgeDecision)
        
        # 설정값 (모델 컨피그)
        self.MAX_REWRITE = 3
        self.MAX_WEB = 3

    async def run_judge_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """GraphState 기반 판례 검증 노드"""
        precedents = state.get("results", [])  # Step 5 결과
        legal_analysis = state.get("legal_analysis", "상표 유사성 판단")
        rewrite_count = state.get("rewrite_count", 0)
        web_search_count = state.get("web_search_count", 0)

        # [상태 제어 1] 한도 초과 시 강제 승인 (Fallback)
        if rewrite_count >= self.MAX_REWRITE and web_search_count >= self.MAX_WEB:
            logger.warning("🚨 모든 검색 재시도 한도 초과. 현재 데이터로 강제 진행.")
            return {"grading_decision": "approved", "refined_precedents": precedents[:10], "is_precedent_exists": len(precedents) > 0}

        # [상태 제어 2] 검색 결과 0건일 때
        if not precedents:
            if rewrite_count < self.MAX_REWRITE:
                return {"grading_decision": "rewrite", "query_feedback": "검색 결과 0건", "rewrite_count": rewrite_count + 1}
            return {"grading_decision": "web_search", "web_search_count": web_search_count + 1}

        # [상태 제어 3] LLM 판사 검증 수행
        # HML 패턴 정보를 포함하여 판사에게 우선순위 힌트 제공
        context_text = "\n".join([
            f"[{i}] {p.get('topic')} | {p.get('hml_pattern')} | {p.get('content')[:500]}..." # 컨텍스트 확장을 위해 500자로 상향
            for i, p in enumerate(precedents[:25]) 
        ])

        system_prompt = """당신은 대한민국 상표 전문 판사입니다. 
제공된 판례 후보들이 사용자 사건의 '법리적 로직' 및 '구도적 유사성'과 부합하는지 엄격히 검토하십시오.
반드시 선택한 인덱스(relevant_indices)의 개수와 그에 대한 근거(reasoning)의 개수를 일치시켜 응답하십시오.

1. 보편적 원칙을 담은 '법리' 청크는 전체 청크 중 40%와, 
2. 우리 사건의 '구도(좌측 나선형, 기하학적 도형)'와 사실관계가 유사한 '본문' 청크는 전체 청크 중 60%를 차지하도록 
반드시 섞어서 최종 승인하십시오. 
사실관계(본문)가 빠진 보고서는 증거력이 부족하므로 엄격히 감점합니다."""

        user_prompt = f"### 사건 분석 가이드\n{legal_analysis}\n\n### 판례 후보군\n{context_text}"

        try:
            result: JudgeDecision = await self.structured_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])

            # [분기 처리] 판사 결정에 따른 상태 반환
            if result.decision == "approve" and result.relevant_indices:
                refined = []
                # [비판적 수정] enumerate를 사용하여 인덱스와 근거의 순서 기반 매칭 수행 (Index Error 방지)
                for i, idx in enumerate(result.relevant_indices):
                    if 0 <= idx < len(precedents) and i < len(result.reasoning):
                        p = precedents[idx].copy()
                        p['judge_reasoning'] = result.reasoning[i]
                        refined.append(p)
                    else:
                        logger.warning(f"⚠️ 인덱스 {idx} 또는 근거 {i}번이 범위를 벗어나 스킵되었습니다.")
                
                return {
                    "grading_decision": "approved",
                    "refined_precedents": refined,
                    "is_precedent_exists": len(refined) > 0
                }

            elif result.decision == "rewrite":
                return {
                    "grading_decision": "rewrite",
                    "query_feedback": result.feedback_or_query,
                    "rewrite_count": rewrite_count + 1
                }

            else: # web_search
                return {
                    "grading_decision": "web_search",
                    "web_search_keywords": [result.feedback_or_query],
                    "web_search_count": web_search_count + 1
                }

        except Exception as e:
            logger.error(f"❌ 검증 프로세스 실패: {e}")
            # 에러 발생 시 최소한의 데이터라도 반환하여 파이프라인 중단 방지
            return {"grading_decision": "approved", "refined_precedents": precedents[:5], "is_precedent_exists": len(precedents) > 0}

# 실행 예시 (테스트용)
if __name__ == "__main__":
    # 파일명은 실제 환경에 맞춰 수정 필요
    try:
        with open("step5_search.json", "r", encoding="utf-8") as f:
            step5_results = json.load(f)

        initial_state = {
            "results": step5_results.get("results", []),
            "legal_analysis": "문자 좌측에 나선형 도형이 배치된 결합상표의 요부 판단 및 식별력 우위 검토",
            "rewrite_count": 0,
            "web_search_count": 0
        }

        judge = Step6PrecedentJudge()
        final_state = asyncio.run(judge.run_judge_node(initial_state))
        
        with open("step6_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(final_state, f, ensure_ascii=False, indent=4)
        
        print(f"✅ 검증 완료: {len(final_state.get('refined_precedents', []))}개의 판례가 최종 채택되었습니다.")
    except FileNotFoundError:
        print("❌ step5_search.json 파일이 없습니다. 경로를 확인해주세요.")