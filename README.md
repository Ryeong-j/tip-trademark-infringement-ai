<h1 align="center">TIP · Trademark Infringement Protector</h1>

<p align="center">외관·호칭·관념 유사도와 판례 RAG로 상표권 침해를 자동 분석합니다</p>

<p align="center">
  <img src="docs/images/overview.svg" alt="전체 구조" width="880">
</p>

| 수상 | 기간 | 인원 | 구분 |
|:---:|:---:|:---:|:---:|
| 🥈 우수상 (3차 프로젝트 2등) | 2026.02 (20일) | 6명 | MS AI School 8기 3차 프로젝트 |

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [LangGraph 워크플로](#2-langgraph-워크플로)
3. [핵심 기능 상세](#3-핵심-기능-상세)
4. [담당 역할](#4-담당-역할)
5. [Azure 활용](#5-azure-활용)
6. [기술 스택](#6-기술-스택)
7. [프로젝트 구조](#7-프로젝트-구조)
8. [실행 방법](#8-실행-방법)
9. [성과](#9-성과)

---

## 1. 프로젝트 개요

- [목차로 돌아가기](#목차)

상표권 침해는 똑같은 상표뿐 아니라 외관·호칭·관념 중 하나라도 비슷해 소비자가 출처를 혼동할 수 있을 때도 성립합니다.
지금은 변리사가 유사 상표를 찾고 판례를 조사해 보고서를 직접 쓰는데, 온라인 판매처가 늘면서 이 방식으로는 감당하기 어려워졌습니다.

| 문제 | 설명 |
|---|---|
| 늘어나는 침해 | 상표 침해 적발 건수가 2023년 83,892건에서<br>2024년 101,344건으로 20.8% 늘었습니다. |
| 수작업 검토 | 유사 상표 100건을 검토하는 데 약 200시간이 듭니다. |
| 교묘한 변형 | 철자는 달라도 발음이 같은 상표는 문자열 비교로 놓칩니다.<br>예: Katalk·Cartok, The Ocean·Diocian |
| 근거 없는 결과 | 기존 서비스는 유사 결과만 나열하고<br>법리 판단이나 판례 근거를 주지 않습니다. |

수치와 사례는 최종 발표자료(6·43·127쪽) 기준입니다.

TIP은 수집한 상표를 보호 상표와 1:1로 비교해 **외관·호칭·관념 유사도**를 병렬로 계산하고, 식별력 법리(요부 관찰·전체 관찰)를 반영한 앙상블로 침해 위험도를 판정합니다.
위험군이면 판례를 찾아 LLM이 검증하고, 파인튜닝한 sLLM이 쓴 보고서를 다시 평가한 뒤 담당 변리사에게 메일로 보냅니다.
이 과정 전체가 Azure ML에서 매일 자동으로 실행됩니다.

### 팀 구성

| 이름 | 역할 | 담당 |
|---|---|---|
| 정성령 (본인) | LLM Engineer<br>Legal Data & RAG | 판례 PDF 파싱·전처리, 청킹 전략<br>법률 특화 검색 쿼리와 판례 검증 |
| 성*훈 | PM · AI Core | 프로젝트 총괄, 상표 탐지·크롭 모델(YOLO + SAM)<br>앙상블 모델 |
| 이*엽 | Data Engineer | 상표 데이터 수집 파이프라인 구축·배포<br>수집 스케줄링·적재 |
| 임*영 | AI Modeling<br>Vision & Concept | 외관·관념 유사도 모델<br>상표 이미지 특징 벡터화 |
| 정*희 | AI Modeling<br>Phonetic | 호칭 유사도 모델<br>한국어 발음 변환·음운 분석 |
| 배*현 | LLM Engineer<br>RAG & DB | Corrective RAG, DB 설계, 코드 통합·배포<br>jina-embeddings-v3·Qwen2.5-7B 파인튜닝 |

역할은 발표자료 8쪽과 원본 README 기준입니다.
이 저장소는 원본 저장소 [jaehyeon0420/tip-project](https://github.com/jaehyeon0420/tip-project)를 커밋 기록째 가져와, 판례 파이프라인 코드(`legal-rag-pipeline/`)와 문서를 더한 것입니다.

---

## 2. LangGraph 워크플로

- [목차로 돌아가기](#목차)

보호 상표와 수집 상표 한 쌍마다 아래 그래프가 실행됩니다.
변리사가 받는 결과는 보고서 한 장이므로, 판례와 보고서에 검증·재시도 루프(Corrective RAG)를 두었습니다.

<p align="center">
  <img src="assets/rag.PNG" alt="TIP LangGraph 워크플로" width="880">
</p>

### 단계별 처리

| 단계 | 처리 | 사용 기술 |
|---|---|---|
| 후보 조회<br>`main.py` | 관리 중인 보호 상표마다<br>상표명 또는 이미지 벡터의 코사인 유사도가<br>0.7 이상이고 상품류 코드가 겹치는<br>수집 상표를 최대 100건 가져옵니다.<br>이미 위험군에 저장된 쌍은 뺍니다. | pgvector<br>asyncpg |
| 외관 유사도<br>`visual_similarity` | 미리 저장한 상표 이미지 벡터끼리<br>코사인 유사도를 계산합니다. | NumPy |
| 호칭 유사도<br>`phonetic_similarity` | 상표명을 한국어 발음 후보로 바꾸고<br>표준 발음으로 고친 뒤, 세 가지 문자열 점수를<br>단어 길이에 따라 섞습니다. | gpt-5.1-chat<br>g2pk, jamo, rapidfuzz |
| 관념 유사도<br>`conceptual_similarity` | 두 상표 이미지의 관념을 글로 묘사하고<br>임베딩해 코사인 유사도를 계산합니다. | gpt-5.1-chat<br>text-embedding-3-large |
| 앙상블<br>`ensemble_model` | 점수를 보정하고 식별력 가중치를 매겨<br>H·M·L·Safe로 판정합니다.<br>Safe면 여기서 끝납니다. | gpt-5.1-chat<br>gpt-4o-mini, pgvector |
| 위험군 저장<br>`save_risk` | H·M·L 판정 결과를<br>`tbl_infringe_risk`에 저장합니다. | PostgreSQL |
| 쿼리 생성<br>`generate_query` | 상표명과 수치를 뺀 법리 용어로<br>판례 검색 쿼리 5개를 만듭니다. | gpt-4o |
| 판례 검색<br>`retrieve_precedents` | HML 패턴 가중치를 준 벡터 검색으로<br>쿼리마다 20건을 찾고,<br>중복을 뺀 상위 50건을 남깁니다. | text-embedding-3-large<br>pgvector |
| 판례 검증<br>`grade_precedents` | 후보 판례를 채택할지, 쿼리를 다시 쓸지,<br>웹 검색으로 보충할지 고릅니다. | gpt-5.1-chat<br>Structured Output |
| 웹 검색<br>`web_search` | 국가법령정보센터 Open API에서<br>판례 목록과 본문을 받아 다시 검증에 넘깁니다. | aiohttp |
| 보고서 생성<br>`generate_report` | 분석 결과와 채택한 판례로<br>침해 분석 보고서를 씁니다. | Qwen2.5-7B (vLLM) |
| 보고서 평가<br>`evaluate_report` | 보고서를 0~100점으로 평가해<br>승인하거나 다시 쓰게 합니다. | gpt-5.1-chat<br>Structured Output |
| 메일 발송<br>`main.py` | 승인된 보고서를 보호 상표 단위로 묶어<br>HTML 메일로 보냅니다. | smtplib |

### 자기 교정 루프

| 루프 | 조건 | 최대 횟수 | 동작 |
|---|---|:---:|---|
| 쿼리 재작성 | 판례 검증 결과가 `rewrite`이거나<br>검색 결과가 0건 | 3회 | 판례 검색 쿼리를 다시 만들어<br>재검색합니다. |
| 웹 검색 보충 | 판례 검증 결과가 `web_search` | 3회 | 국가법령정보센터 판례를 받아<br>다시 검증합니다. |
| 보고서 재생성 | 보고서 평가 70점 미만 | 3회 | 보고서를 다시 생성합니다. |
| 판례 단계로 복귀 | 보고서 재생성 3회를 모두 씀 | 쿼리 재작성<br>한도 안 | 쿼리 생성부터 다시 실행합니다. |
| 강제 진행 | 쿼리 재작성과 웹 검색을<br>각각 3회 씀 | - | 지금까지 찾은 판례로<br>보고서를 만듭니다. |

재시도 한도와 임계값은 `src/configs/model_config.yaml`에서 관리합니다.

---

## 3. 핵심 기능 상세

- [목차로 돌아가기](#목차)

### 3.1 3-Track 유사도

| 관점 | 계산 방법 | 검증 |
|---|---|---|
| 외관 | 수집 단계에서 저장한 ResNet50 기반<br>이미지 벡터의 코사인 유사도 | 백본 비교 (발표 32쪽)<br>ResNet50 약 92%<br>EfficientNet-B0 87% |
| 호칭 | gpt-5.1-chat이 상표명을 한국어 발음 후보로 바꾸고,<br>g2pk 표준 발음에 3-Tier 점수 규칙을 적용 | Golden Set 49건 (발표 48쪽)<br>Accuracy 51.0% → 70.67% |
| 관념 | gpt-5.1-chat이 사전적 정의·시각적 뉘앙스·<br>종합적 관념을 묘사하고, text-embedding-3-large<br>임베딩의 코사인 유사도를 계산 | 유사·비유사 비율을 바꾼<br>두 세트로 교차 테스트<br>(발표 39쪽) |

호칭의 3-Tier 규칙은 단어 길이에 따라 세 점수의 비중을 바꿉니다.
자모 점수는 초성 ㄲ/ㅋ(0.96)나 종성 ㄹ 유무(0.98)처럼 실제로 비슷하게 들리는 차이를 부분 점수로 인정합니다.

| 경우 | 조건 | 비중 |
|---|---|---|
| 짧은 단어 | 긴 쪽 3글자 이하, 길이 비율 0.7 이상 | 자모 50 · Jaro-Winkler 30 · Partial Ratio 20 |
| 긴 단어 | 긴 쪽 4글자 이상, 길이 비율 0.7 이상 | Jaro-Winkler 50 · 자모 30 · Partial Ratio 20 |
| 길이 차이 큼 | 길이 비율 0.7 미만 | Partial Ratio 70 · 자모 20 · Jaro-Winkler 10 |

### 3.2 법리 반영 앙상블

세 점수를 단순 평균하지 않고, 상표법의 식별력·요부 관찰 법리를 규칙으로 옮겼습니다.

| 단계 | 처리 | 사용 기술 |
|---|---|---|
| 점수 보정 | 구간별 선형 보정으로 세 점수를 0~1 척도로 맞춥니다.<br>예: 호칭 73점 → 0.55, 80점 → 0.8 | `model_config.yaml`<br>기준점 |
| 거절 사유 검색 | 보호 상표 묘사로 검색 쿼리를 만들어<br>특허청 거절 사유 사례를 최대 10건 찾습니다. | gpt-4o-mini<br>pgvector |
| 식별력 평가 | 외관·호칭·관념 요소마다 식별력 등급(1~5)을 매기고<br>가중치 1.0·0.8·0.6·0.2·0.05로 바꿉니다. | gpt-5.1-chat |
| 요부 관찰 | 가중치 0.8 이상이면서 점수 0.7 이상인 요소가 있으면<br>그중 가장 높은 점수를 채택합니다. | 규칙 |
| 전체 관찰 | 그 밖에는 가중 RMS √(Σw·s² / Σw)로 종합합니다.<br>0점 항목은 빼고, 관념만 높고 외관·호칭이 모두<br>0.3 미만이면 관념 점수를 0.8배 합니다. | 규칙 |
| 위험도 | 0.70 이상 H, 0.55 이상 M, 0.40 이상 L,<br>그 밖은 Safe입니다. | 규칙 |

튜닝 전후 결과는 [9. 성과](#9-성과)에 정리했습니다.

### 3.3 Corrective RAG 판례 검색

판례 검색 로직은 [4. 담당 역할](#4-담당-역할)의 판례 파이프라인에서 설계해 본 시스템에 옮긴 것입니다.
쿼리에는 보호 상표명과 수치를 쓰지 않고, 사건 점수로 만든 HML 패턴(관념·외관·호칭의 High·Medium·Low)이 같은 판례에 가중치를 줍니다.
gpt-5.1-chat이 `JudgeDecision` 스키마로 채택·재작성·웹 검색을 정하고, 각 결정은 LangGraph 조건부 엣지로 이어집니다.

### 3.4 보고서 생성·평가

보고서는 법률 용어로 판례를 인용해야 하므로, 법률 도메인에 맞게 파인튜닝한 sLLM을 썼습니다.
Azure ML 16GB VRAM에서 학습할 수 있는 모델 중 지식·추론(MMLU-Pro)과 지시 이행(MT-Bench) 점수가 가장 높은 Qwen2.5-7B를 골랐습니다.

<p align="center">
  <img src="assets/tip-llm-benchmark.jpg" alt="sLLM 후보 벤치마크 비교" width="560">
</p>

- 가중치만 약 16GB여서 QLoRA(4bit 양자화 + 어댑터)로 학습했고, Training Loss는 약 1.2에서 수렴했습니다.
- 학습한 모델은 Azure ML Managed Online Endpoint에서 vLLM으로 서빙합니다(temperature 0.1, max_tokens 3000, top_p 0.9).
- gpt-5.1-chat이 `EvaluationResult` 스키마로 0~100점과 피드백을 내고, 70점 미만이면 보고서를 다시 생성합니다.

<p align="center">
  <img src="assets/tip-qwen-weight.jpg" alt="Qwen2.5-7B 가중치 파일 크기" width="520">
  <img src="assets/tip-hyperparam.PNG" alt="QLoRA 학습 설정" width="230">
</p>

### 3.5 메일 발송

승인된 보고서를 보호 상표 단위로 묶어, 상표 이미지를 본문에 넣은 HTML 메일로 담당 변리사에게 보냅니다.
보고서의 참조 판례에는 판례 DB에 적재한 요지집 파일 이름과 시작 쪽 번호가 그대로 들어갑니다.

<p align="center">
  <img src="assets/email-report-1.PNG" alt="메일 보고서 예시 1" width="720">
</p>
<p align="center">
  <img src="assets/email-report.PNG" alt="메일 보고서 예시 2" width="720">
</p>

---

## 4. 담당 역할

- [목차로 돌아가기](#목차)

판례 데이터 파트(LLM Engineer · Legal Data & RAG)를 맡았습니다.
판결문 요지집 PDF를 검색 가능한 판례 벡터 DB로 만들고, 사건 특성에 맞춰 판례를 찾고 검증하는 로직을 설계했습니다.
코드는 [`legal-rag-pipeline/`](legal-rag-pipeline/)에 있습니다.

<p align="center">
  <img src="docs/images/legal-rag-pipeline.svg" alt="판례 RAG 파이프라인" width="880">
</p>

### 맡은 일

| 단계 | 처리 | 사용 기술 |
|---|---|---|
| 하이브리드 파서<br>step0 | 본문은 PyMuPDF로 바로 뽑고, 표는 이미지로 렌더링해<br>OCR로 읽습니다. 표 유형(2열·3열)을 자동 판별해<br>사건번호 이력(심판 → 특허법원 → 대법원), 지정상품,<br>상표 이미지를 구조화합니다. | PyMuPDF<br>Tesseract OCR |
| 법률 문서 정제<br>step1 | OCR 노이즈 단어와 쪽 번호를 지우고,<br>흩어진 글자·조사를 붙이며<br>원고·피고·상표법 같은 법률 용어 띄어쓰기를 바로잡습니다. | 정규식 |
| 하이브리드 청킹<br>step2 | 날짜·법조문의 마침표를 보호해 문장을 나누고,<br>이웃한 문장의 의미 유사도가 0.6 미만인 곳에서 자릅니다.<br>장·항 머리, 1,000자 상한, 결론부 병합 같은<br>구조 규칙을 함께 씁니다. | text-embedding-3-large<br>NumPy |
| HML 태깅<br>step2 | 청크를 법리·본문으로 나누고,<br>관념·외관·호칭 키워드 수로 HML 패턴을 붙입니다.<br>키워드 뒤 90자 안에 '않다·차이·없다' 같은<br>부정 표현이 있으면 세지 않습니다. | 정규식 |
| 임베딩·적재<br>step3·4 | 사건번호·topic·HML 태그를 붙인 청크를<br>3072차원으로 임베딩해<br>`tbl_precedent`에 50건 단위로 적재합니다. | text-embedding-3-large<br>pgvector |
| 법률 특화<br>멀티쿼리 검색<br>step5 | 상표명·수치를 금지한 법리 쿼리 5개를 만들고,<br>HML 일치 1.2배·절차 나열 본문 0.5배 가중치와<br>법리 8 : 본문 12 비율로 찾아 상위 50건을 고릅니다. | gpt-4o<br>pgvector |
| LLM 판사 검증<br>step6 | 상위 25건을 보고 채택·쿼리 재작성·웹 검색 중<br>하나를 고르고, 채택한 판례마다 근거를 짝지어 남깁니다.<br>한도를 넘기거나 호출이 실패해도 멈추지 않게 했습니다. | gpt-4o<br>Structured Output |

### 설계 포인트

- 문장 임베딩은 의미가 바뀌는 경계를 찾는 데만 쓰고, 검색에는 태그를 붙인 청크 전체를 다시 임베딩했습니다.
- 그냥 검색하면 판단 기준 같은 일반 법리 청크만 몰려와서, 법리와 본문을 나눠 4:6 비율로 가져왔습니다(발표 72쪽).
- 판례에는 특정 상표명이나 '유사도 0.8' 같은 수치가 나오지 않으므로, 쿼리는 법리 용어로 상황을 추상화하게 했습니다.
- 사건과 같은 관념·외관·호칭 양상을 다룬 판례가 먼저 오도록 HML 패턴이 같으면 점수를 1.2배 했습니다(발표 75쪽).

### 본 시스템(`src/`)과의 연결

판례 파이프라인이 만든 `tbl_precedent`를 본 시스템의 판례 검색 노드가 그대로 조회합니다.
검색·검증 로직도 아래처럼 같은 형태로 통합되었습니다.

| legal-rag-pipeline | 본 시스템 `src/` |
|---|---|
| step2·4: `topic`, `hml_pattern`을 붙여<br>`tbl_precedent`에 적재 | `tools/vector_store.py`의 `search_precedent()`가<br>같은 테이블·컬럼을 조회 |
| step5: HML 1.2배·본문 0.5배·<br>법리/본문 분리 검색 SQL | `tools/vector_store.py`의<br>`search_precedent()` SQL |
| step5: `_score_to_hml()` | `utils/format.py`의 `score_to_hml()` |
| step5: 상표명·수치를 금지한<br>쿼리 생성 프롬프트 | `configs/prompts.yaml`의 `query_generation` |
| step5: 법리 비율 0.4, 쿼리당 20건,<br>상위 50건 | `configs/model_config.yaml`의<br>`precedent.legal_ratio`·`top_k`<br>`services/precedent.py` |
| step6: `JudgeDecision`<br>(approve·rewrite·web_search),<br>재시도 각 3회 | `model/schema.py`의 `JudgeDecision`<br>`services/precedent.py`의 `grade_precedents()` |

단독 실행 예시에서는 LLM 판사가 후보 중 5건(법리 2, 본문 3)을 채택했습니다.
실행 방법과 결과는 [legal-rag-pipeline/README.md](legal-rag-pipeline/README.md)에 정리했습니다.

### 회고

- 스캔본과 비정형 표가 섞여 있어 OCR 기반 표 판별과 파싱이 가장 까다로웠습니다.
- 청킹 임계값 0.6을 고정값으로 썼습니다. 문체나 문단 복잡도에 따라 바꿨다면 더 정교하게 나눌 수 있었을 것입니다.

---

## 5. Azure 활용

- [목차로 돌아가기](#목차)

학습·서빙·일일 배치는 Azure ML에서, 모델 호출은 Azure OpenAI 배포 4개로 역할을 나눠 운영했습니다.
판례 파이프라인에서는 Azure OpenAI의 임베딩·GPT 배포를 직접 호출했습니다.

<p align="center">
  <img src="docs/images/azure.svg" alt="Azure 리소스 구성" width="880">
</p>

### 5.1 리소스별 설정과 이유

#### Azure OpenAI

- 설정: 배포 4개(`gpt-5.1-chat`, `gpt-4o`, `gpt-4o-mini`, `text-embedding-3-large`). `src/container.py`가 배포별 클라이언트를 한 번만 만들어 재사용합니다.
- 이유: 발음 변환·판정처럼 문맥 추론이 필요한 곳은 비용을 감수하고 gpt-5.1-chat을 쓰고(발표 94쪽), 검색 쿼리 생성은 gpt-4o·gpt-4o-mini에 맡겼습니다.

#### Azure ML Compute Cluster

- 설정: `Standard_DS3_v2`, 노드 min 0 · max 1, 작업 제한 시간 6시간
- 이유: 작업이 없으면 노드가 0으로 줄어 대기 비용이 들지 않습니다.

#### Azure ML Pipeline Job + Schedule

- 설정: Cron `0 1 * * *`(UTC) = 매일 KST 10:00, Command 단계에서 `python -m src.main` 실행
- 이유: 매일 같은 시각에 새 수집 상표를 자동으로 점검합니다. 스케줄은 등록 시점의 코드 스냅샷으로 돌기 때문에 코드를 고치면 다시 등록합니다.

#### 커스텀 Docker 환경

- 설정: `mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04` 기반, MeCab-ko·mecab-ko-dic 소스 빌드, OpenJDK 11, NLTK cmudict
- 이유: pip만으로 설치되지 않는 한국어 형태소 분석기를 이미지에 고정해, 어느 노드에서 떠도 같은 환경으로 실행됩니다.

#### Managed Online Endpoint

- 설정: vLLM으로 Qwen2.5-7B 파인튜닝 모델 서빙, OpenAI 호환 API(모델 이름 `trademark-analysis`)
- 이유: 보고서 작성 모델을 직접 서빙해 상용 API 대비 비용을 줄이고, Azure OpenAI와 같은 `openai` SDK로 호출합니다.

#### Azure ML GPU 학습

- 설정: 16GB VRAM, QLoRA(4bit 양자화 + 어댑터), batch 4 · gradient accumulation 8 · epoch 15 · learning rate 1e-4
- 이유: 가중치만 약 16GB라 그대로는 학습·추론이 불가능해, 메모리를 약 1/4로 줄였습니다(발표 79쪽).

#### Azure ML Compute Cluster (수집)

- 설정: Compute Job으로 GPU를 쓰는 수집·전처리 파이프라인 실행
- 이유: 처음 고른 Azure Container Jobs에서는 GPU를 할당받을 수 없어 Compute Cluster로 옮겼습니다(발표 124쪽).

#### Azure Computer Vision

- 설정: 상표 탐지·크롭 API를 먼저 시험
- 이유: 유명 상표(Starbucks)는 찾았지만 일반 상표는 탐지하지 못해, YOLOv11 + SAM 자체 모델로 바꿨습니다(발표 15쪽).

### 5.2 담당 파트에서 쓴 Azure 리소스

#### Azure OpenAI `text-embedding-3-large`

- 설정: step2 문장 임베딩(20개씩 REST 호출), step3 청크 임베딩(16개씩, 최대 10회 재시도, 3072차원 검증), step5 쿼리 임베딩
- 이유: 본 시스템의 판례 검색과 같은 모델·차원이어야 `tbl_precedent`를 그대로 검색할 수 있습니다. 호출 사이에 짧게 쉬고 실패하면 간격을 늘려 다시 시도해 호출 한도에 대응했습니다.

#### Azure OpenAI `gpt-4o`

- 설정: step5 쿼리 생성(JSON 응답), step6 판례 검증(Structured Output, temperature 0)
- 이유: 판정을 Pydantic 스키마로 받아 approve·rewrite·web_search 분기를 코드에서 바로 처리합니다.

#### 역할별 엔드포인트 설정

- 설정: `AZURE_EMBEDDING_*`, `AZURE_OPENAI_*`, `AZURE_JUDGE_*` 환경변수
- 이유: 임베딩·쿼리 생성·판정 모델을 서로 다른 리소스나 배포로 바꿔 끼울 수 있습니다.

Azure ML에서 실행한 일일 배치 작업(`tip-batch-job`) 화면입니다. 작성자 이름은 가렸습니다.

<p align="center">
  <img src="docs/images/azure-ml-job.png" alt="Azure ML 일일 배치 작업 실행 화면" width="720">
</p>

---

## 6. 기술 스택

- [목차로 돌아가기](#목차)

| 분류 | 기술 | 용도 |
|---|---|---|
| 오케스트레이션 | LangGraph, LangChain | 병렬 분기, 조건부 라우팅, 자기 교정 루프 |
| LLM | Azure OpenAI<br>(gpt-5.1-chat, gpt-4o, gpt-4o-mini) | 판정·평가, 이미지 묘사,<br>발음 변환, 검색 쿼리 생성 |
| sLLM | Qwen2.5-7B + QLoRA, vLLM | 침해 분석 보고서 작성과 서빙 |
| 임베딩 | text-embedding-3-large<br>jina-embeddings-v3 | 관념·판례·거절 사유 검색<br>상표명 벡터(수집 단계, MNRL 파인튜닝) |
| 데이터베이스 | PostgreSQL + pgvector<br>asyncpg, SQLAlchemy | 벡터 검색<br>상표·판례·위험군 저장 |
| 한국어 처리 | g2pk, python-mecab-ko<br>jamo, rapidfuzz | 표준 발음, 자모 분해, 문자열 유사도 |
| 문서 처리 | PyMuPDF, Tesseract OCR | 판결문 요지집 PDF 파싱 |
| 설정·검증 | Pydantic v2, PyYAML, Jinja2 | 구조화 출력 스키마<br>임계값·프롬프트 관리 |
| 인프라 | Azure ML, Docker | 일일 배치, 모델 서빙, 실행 환경 고정 |
| 테스트 | pytest, pytest-asyncio | 단위·통합·E2E 테스트 |

### LLM 역할 구성

| 역할 | 모델 | 쓰는 곳 | 호출 방식 |
|---|---|---|---|
| 판정·평가 | gpt-5.1-chat | 판례 검증, 보고서 평가,<br>식별력 등급 | Azure OpenAI<br>Structured Output·JSON |
| 묘사·변환 | gpt-5.1-chat | 관념 묘사,<br>보호 상표 시각 묘사,<br>호칭 발음 변환 | Azure OpenAI<br>(이미지 입력 포함) |
| 쿼리 생성 | gpt-4o<br>gpt-4o-mini | 판례 검색 쿼리<br>거절 사유 검색 쿼리 | Azure OpenAI |
| 보고서 작성 | Qwen2.5-7B<br>파인튜닝 | 침해 분석 보고서 | vLLM, Azure ML<br>Online Endpoint |
| 임베딩 | text-embedding-3-large | 관념 유사도,<br>판례·거절 사유 검색 | Azure OpenAI |

---

## 7. 프로젝트 구조

- [목차로 돌아가기](#목차)

프롬프트·임계값·재시도 한도는 YAML로 관리하고, 그래프 노드는 상태만 주고받으며 실제 로직은 `services/`에 둡니다.

```
tip-trademark-infringement-ai/
├── src/
│   ├── main.py              # 배치 진입점: 후보 조회 → 쌍마다 그래프 실행 → 메일 발송
│   ├── container.py         # Azure OpenAI·vLLM·VectorStore 클라이언트 (싱글톤)
│   ├── configs/             # model_config.yaml(임계값·재시도), prompts.yaml(Jinja2 프롬프트)
│   ├── graph/               # workflow.py(StateGraph), state.py, nodes/(유사도·판례·보고서·웹 검색)
│   ├── services/            # 외관·호칭·관념 점수, 앙상블, 판례 RAG, 보고서, 메일
│   ├── tools/               # vector_store.py(pgvector 조회), web_search.py(국가법령정보센터 API)
│   ├── model/schema.py      # Pydantic 스키마 (JudgeDecision, EvaluationResult 등)
│   └── utils/               # DB 풀, 포맷·발음 변환, LLM 호출, 로거
├── legal-rag-pipeline/      # 판례 PDF → 판례 벡터 DB 구축과 검색·검증 (step0~step6, 담당)
├── tests/                   # 단위 · 통합 · E2E 테스트
├── docs/images/             # README 구조도와 캡처
├── assets/                  # 원본 저장소 이미지
├── Dockerfile               # Azure ML 실행 환경 이미지 (MeCab-ko, Java 11)
└── requirements.txt
```

---

## 8. 실행 방법

- [목차로 돌아가기](#목차)

### 본 시스템 (`src/`)

```bash
pip install -r requirements.txt
# MeCab-ko·mecab-ko-dic 설치와 NLTK cmudict 다운로드가 필요합니다 (Dockerfile 참고)
python -m src.main
```

환경변수는 `.env` 또는 실행 환경에 넣습니다. 아래 표는 이름만 적었습니다.

| 용도 | 환경변수 |
|---|---|
| DB | `DB_URL` |
| Azure OpenAI | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` |
| vLLM 엔드포인트 | `VLLM_API_URL`, `VLLM_API_KEY` |
| 메일 | `SMTP_SERVER`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` |
| 국가법령정보센터 API | `OPEN_API_USER_ID`, `OPEN_API_SEARCH_URL`, `OPEN_API_SERVICE_URL` |

- Azure OpenAI 리소스에 `gpt-5.1-chat`, `gpt-4o`, `gpt-4o-mini`, `text-embedding-3-large` 배포가 있어야 합니다.
- Azure ML 작업·스케줄 정의(`job.yaml`, `pipeline-job.yaml`, `schedule.yaml`)는 원본 저장소에서도 버전 관리에서 빠져 있어 포함되지 않았습니다. `Dockerfile`은 그 작업의 실행 환경 이미지입니다.

### 테스트

```bash
pip install pytest pytest-asyncio
pytest tests
```

`tests/integration/`은 `.env`를 읽어 실제 DB·API를 호출하며, 환경변수가 없으면 건너뜁니다.

### 판례 DB 구축 (`legal-rag-pipeline/`)

단계별 실행 순서와 환경변수는 [legal-rag-pipeline/README.md](legal-rag-pipeline/README.md#5-실행-방법)를 참고하세요.

---

## 9. 성과

- [목차로 돌아가기](#목차)

| 항목 | 결과 | 근거 |
|---|---|---|
| 수상 | MS AI School 8기 Final AI Project 우수상<br>(3차 프로젝트 2등) | 상장 |
| 앙상블 튜닝 전후<br>(평가 299쌍) | **Recall 91.8%** (+11.5%p)<br>Accuracy 80.7% (+6.7%p)<br>AUC 0.857 (+0.064) | 발표 64·65쪽 |
| 호칭 모델<br>(Golden Set 49건) | Accuracy 51.0% → 70.67%<br>Recall 80.33% → 91.80% | 발표 48쪽 |
| 외관 백본 선정 | ResNet50 약 92%<br>EfficientNet-B0 87% | 발표 32쪽 |
| 상표명 임베딩<br>(jina-embeddings-v3<br>MNRL 파인튜닝) | Accuracy 85% → 93% | 원본 README |
| 판례 RAG 동작 예시 | LLM 판사가 후보 중 5건 채택<br>(법리 2, 본문 3) | `legal-rag-pipeline/`<br>`results/` |

평가 299쌍은 판례에서 유사 판결이 난 123쌍, 비유사 판결이 난 76쌍, 같은 상품류에서 무작위로 짝지은 100쌍으로 구성했습니다(발표 64쪽).

<p align="center">
  <img src="docs/images/award.jpg" alt="우수상 상장" width="360">
</p>
