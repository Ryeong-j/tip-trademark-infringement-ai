<h1 align="center">legal-rag-pipeline</h1>

<p align="center">상표 판결문 요지집 PDF를 판례 검색 DB로 만드는 법률 RAG 파이프라인</p>

<p align="center">
  <img src="../docs/images/legal-rag-pipeline.svg" alt="판례 RAG 파이프라인" width="880">
</p>

| 담당 | 상위 프로젝트 | 기간 | 구분 |
|:---:|:---:|:---:|:---:|
| 정성령<br>LLM Engineer · Legal Data & RAG | [TIP](../README.md) · 우수상 | 2026.02 (20일) | MS AI School 8기<br>3차 프로젝트 |

## 목차

1. [개요](#1-개요)
2. [단계별 처리](#2-단계별-처리)
3. [설계 포인트](#3-설계-포인트)
4. [본 시스템과의 연결](#4-본-시스템과의-연결)
5. [실행 방법](#5-실행-방법)
6. [결과 예시](#6-결과-예시)
7. [회고](#7-회고)

---

## 1. 개요

- [목차로 돌아가기](#목차)

침해 분석 보고서는 "어떤 판례에 비추어 유사한가"라는 근거가 있어야 설득력이 생깁니다.
그런데 원천 자료인 「상표 판결문 요지집」 PDF는 상표 이미지가 든 표와 판결 본문이 섞여 있고, 표 안 글자는 OCR로 읽어야 합니다.
이 파이프라인은 PDF를 판례 벡터 DB로 만들고, 사건마다 법리 쿼리로 판례를 찾아 LLM이 검증하는 과정을 단계별 스크립트로 구현합니다.

| 입력 | 출력 | 쓰는 곳 |
|---|---|---|
| 상표 판결문 요지집<br>22·24·25호 PDF | PostgreSQL + pgvector `tbl_precedent`<br>(3072차원 청크 벡터) | 본 시스템의<br>판례 검색·검증 노드 |

---

## 2. 단계별 처리

- [목차로 돌아가기](#목차)

| 단계 | 처리 | 사용 기술 |
|---|---|---|
| step0 파싱 | 본문은 PyMuPDF로 뽑고,<br>표는 이미지로 렌더링해 OCR로 읽습니다.<br>사건번호 이력, 지정상품, 상표 이미지를 저장합니다. | PyMuPDF<br>Tesseract (kor+eng) |
| step1 정제 | OCR 노이즈 단어와 쪽 번호를 지우고,<br>흩어진 글자·조사와 법률 용어 띄어쓰기를 바로잡습니다. | 정규식 |
| step2 청킹 | 문장 임베딩 유사도와 장·항 구조 규칙으로 청크를 나누고,<br>topic과 HML 패턴을 붙입니다. | Azure OpenAI 임베딩<br>NumPy |
| step3 임베딩 | 사건번호·topic·HML 태그를 붙인 청크를<br>16개씩 3072차원 벡터로 바꿉니다. | text-embedding-3-large |
| step4 적재 | pgvector 확장과 테이블을 확인하고<br>50건 단위로 커밋합니다. | SQLAlchemy<br>pgvector |
| step5 검색 | 법리 쿼리 5개를 만들고<br>HML 가중 하이브리드 검색으로 상위 50건을 고릅니다. | gpt-4o<br>pgvector |
| step6 검증 | LLM 판사가 후보를 보고<br>채택·쿼리 재작성·웹 검색 중 하나를 고릅니다. | gpt-4o<br>Structured Output |

### step0 하이브리드 파싱

- 표 밖 본문은 `get_text("dict")`로 바로 뽑고, 머리말·꼬리말(위아래 5%)과 표 안 글자는 본문에서 뺍니다.
- 표는 '선사용·사용상품·사용상표' 키워드나 표 너비로 2열·3열을 판별하고, 칸마다 4배 확대·흑백 이진화한 뒤 다시 OCR합니다.
- `2019후10418` 같은 사건번호를 모두 뽑아 심판 → 특허법원 → 대법원 이력(`ruling_history`)으로 저장하고, 마지막 번호를 대표 사건번호로 씁니다.
- PDF 세 개는 `multiprocessing.Pool`로 동시에 처리합니다.

### step2 하이브리드 청킹과 메타데이터

- 날짜(`2023. 1. 5.`)와 법조문(`제34조 제1항`)의 마침표가 문장 경계로 잘리지 않게 보호한 뒤 문장을 나눕니다.
- 이웃한 2문장 창의 평균 벡터끼리 코사인 유사도가 0.6 미만이고 청크가 300자 이상이면 자릅니다. 장·항 머리는 새 청크로 시작하고, 1,000자를 넘기면 자르며 1,300자에서는 강제로 자릅니다.
- 장·항 머리로 시작하지 않는 180자 미만 조각과, 앞 45자 안에 '소결·결론·주문' 등이 있는 결론부는 앞 청크에 합칩니다.
- 청크 앞 200자에 '관련 법리·판단 기준·상표법 제n조'가 있으면 `법리`, 아니면 `본문`으로 나눕니다.
- 관념(C)·외관(V)·호칭(P) 키워드를 세어 3회 이상 H, 1회 이상 M, 없으면 L로 바꿔 `MHM`처럼 붙입니다. 키워드 뒤 90자 안에 '않다·어렵다·차이·없다' 같은 부정 표현이 있으면 세지 않습니다.

### step5·6 검색과 검증

- 쿼리 생성: 앙상블 출력(지정상품, 시각 묘사, 요소별 가중치·점수)을 받아 상표명과 수치를 금지한 법리 쿼리 5개를 JSON으로 만듭니다.
- 하이브리드 점수: `코사인 유사도 × 1.2 (HML 일치) × 0.5 (본문이 판결·선고·법조문 나열 위주)`
- 비율: 쿼리마다 법리 8건과 본문 12건을 가져와 중복을 없애고 점수순 50건을 남깁니다.
- 검증: 상위 25건(각 500자)을 `JudgeDecision` 구조로 판정하고, 채택한 판례 인덱스와 근거를 같은 순서로 짝짓습니다.
- 재작성·웹 검색이 모두 3회에 이르면 상위 10건으로 승인하고, 호출이 실패하면 상위 5건으로 진행해 파이프라인이 멈추지 않게 했습니다.

---

## 3. 설계 포인트

- [목차로 돌아가기](#목차)

| 결정 | 이유 |
|---|---|
| 문장 임베딩과<br>청크 임베딩을 따로 둠 | 문장 임베딩은 의미가 바뀌는 경계를 찾는 데만 쓰고,<br>검색에는 태그를 붙인 청크 전체의 의미가 필요합니다. |
| topic으로 법리·본문을<br>나눠 4:6으로 가져옴 | 그냥 검색하면 판단 기준 같은 일반 법리 청크만 몰려와<br>사실관계가 비슷한 본문이 빠집니다(발표 72쪽). |
| 쿼리에서<br>상표명·수치를 금지 | 판례에는 특정 상표명이나 '유사도 0.8' 같은 수치가 나오지 않아,<br>법리 용어로 상황을 추상화해야 맞는 판례가 걸립니다. |
| HML 패턴이 같으면 1.2배 | 사건과 같은 관념·외관·호칭 양상을 다룬 판례가<br>먼저 오게 합니다(발표 75쪽). |
| 절차 나열 본문은 0.5배 | 실질 판단 없이 판결·선고·법조문만 나열한 청크가<br>상위를 차지하지 않게 합니다. |

---

## 4. 본 시스템과의 연결

- [목차로 돌아가기](#목차)

이 파이프라인이 만든 `tbl_precedent`를 본 시스템(`src/`)의 판례 검색 노드가 그대로 조회합니다. 검색·검증 로직도 같은 형태로 통합되었습니다.

| legal-rag-pipeline | 본 시스템 `src/` |
|---|---|
| step2·4: `topic`, `hml_pattern`을 붙여<br>`tbl_precedent`에 적재 | `tools/vector_store.py`의 `search_precedent()`가<br>같은 테이블·컬럼을 조회 |
| step5: HML 1.2배·본문 0.5배·<br>법리/본문 분리 검색 SQL | `tools/vector_store.py`의<br>`search_precedent()` SQL |
| step5: `_score_to_hml()` | `utils/format.py`의 `score_to_hml()` |
| step5: 상표명·수치를 금지한<br>쿼리 생성 프롬프트 | `configs/prompts.yaml`의 `query_generation` |
| step5: 법리 비율 0.4, 쿼리당 20건,<br>상위 50건 | `configs/model_config.yaml`의<br>`precedent.legal_ratio`·`top_k`<br>`services/precedent.py` |
| step6: `JudgeDecision`<br>(approve·rewrite·web_search),<br>재시도 각 3회 | `model/schema.py`의 `JudgeDecision`<br>`services/precedent.py`의 `grade_precedents()` |

---

## 5. 실행 방법

- [목차로 돌아가기](#목차)

### 준비

```bash
cd legal-rag-pipeline
pip install -r requirements.txt
```

- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)과 한국어(`kor`) 데이터를 설치합니다. 기본 경로가 아니면 `TESSERACT_CMD`로 실행 파일 경로를 지정합니다.
- step4·5에는 pgvector 확장을 쓸 수 있는 PostgreSQL이 필요합니다.
- 「상표 판결문 요지집」 22·24·25호 PDF를 이 폴더에 둡니다. 파일 이름과 파싱 시작 쪽은 `step0_parsing.py`의 `TARGET_CONFIG`에 있으며, 원문 PDF와 중간 산출물은 저장소에 넣지 않았습니다.

### 환경변수

`.env`(저장소에 올리지 않음) 또는 셸 환경변수로 넣습니다. 이름만 적었습니다.

| 환경변수 | 쓰는 단계 | 설명 |
|---|---|---|
| `TESSERACT_CMD` | step0 | Tesseract 실행 파일 경로 (선택) |
| `AZURE_EMBEDDING_ENDPOINT`<br>`AZURE_EMBEDDING_API_KEY` | step2·3·5 | 임베딩용 Azure OpenAI |
| `AZURE_EMBEDDING_DEPLOYMENT_NAME` | step2·5 | 임베딩 배포 이름<br>(step5 기본값 `text-embedding-3-large`) |
| `DATABASE_URL` | step4·5 | PostgreSQL 접속 URL<br>(SQLAlchemy 형식) |
| `AZURE_OPENAI_ENDPOINT`<br>`AZURE_OPENAI_API_KEY`<br>`AZURE_OPENAI_DEPLOYMENT_NAME` | step5 | 쿼리 생성용 Azure OpenAI<br>(기본 배포 `gpt-4o`) |
| `AZURE_JUDGE_API_ENDPOINT`<br>`AZURE_JUDGE_API_KEY`<br>`AZURE_JUDGE_DEPLOYMENT_NAME` | step6 | 판례 검증용 Azure OpenAI<br>(기본 배포 `gpt-4o`) |

- `AZURE_EMBEDDING_ENDPOINT`는 step2·5에서는 리소스 주소(`https://<리소스>.openai.azure.com`)로, step3에서는 임베딩 요청 전체 URL(`…/openai/deployments/<배포 이름>/embeddings?api-version=…`)로 씁니다. step3을 돌릴 때는 전체 URL로 바꿔 주세요.
- 본 시스템(`src/`)은 DB 주소를 `DB_URL`로 읽고, 이 파이프라인은 `DATABASE_URL`로 읽습니다.

### 실행 순서

step1부터는 입력·출력 파일을 현재 폴더 기준으로 다루므로 이 폴더 안에서 실행합니다.

```bash
python step0_parsing.py                  # PDF → step0_parsing.json, step0_parsing_image/
python step1_cleansing.py                # → step1_cleansing.json
python step2_semantic_chunking_final.py  # → step2_semantic_chunking_final.json
python step3_embedding_final.py          # → step3_embedding_final.npz
python step4_uploadDB_final.py           # → tbl_precedent 적재
python step5_search_final.py             # 예시 사건 검색 → step5_final5.json
python step6_evaluation_final.py         # step5 결과 검증 → step6_final.json
```

step5·6의 `__main__`에는 시연용 예시 사건(상표명 `AURORA`, 고급 손목시계, 문자 왼쪽 나선형 도형)이 들어 있습니다.
실제 사건은 `TrademarkSituationalSearch.hybrid_search()`에 앙상블 출력 딕셔너리를 넘겨 실행합니다.

---

## 6. 결과 예시

- [목차로 돌아가기](#목차)

`results/`에는 예시 사건 하나를 돌린 출력이 있습니다. 정량 평가가 아니라 동작을 확인하는 예시입니다.

`step6_final.json`에서 LLM 판사는 후보 중 5건을 채택했습니다(`approved`).
법리 2건과 본문 3건으로, 프롬프트에서 지시한 4:6 비율과 같습니다.

| 사건번호 | 사건 이력 | topic | HML (C-V-P) | 점수 |
|---|---|:---:|:---:|:---:|
| 2019후10418 | 2017당1445 → 2019후10418 | 본문 | MHM | 0.561 |
| 2022허2714 | 2020당2385 → 2022허2714 | 본문 | HMH | 0.546 |
| 2022허2707 | 2020당2384 → 2022허2707 | 본문 | MHH | 0.526 |
| 2023후10682 | 2021원1695 → 2022허5768 → 2023후10682 | 법리 | HHM | 0.505 |
| 2021후10039 | 2018당4332 → 2020허1137 → 2021후10039 | 법리 | MHH | 0.490 |

판례마다 LLM이 남긴 채택 근거(`judge_reasoning`)가 붙어 있습니다.
`step5_search_final.json`은 다른 예시 사건의 쿼리 5개를 담은 이전 버전 출력이라 형식이 조금 다르고, 검색 결과 목록은 비어 있습니다.

---

## 7. 회고

- [목차로 돌아가기](#목차)

- 스캔본과 비정형 표가 섞여 있어 OCR 기반 표 판별과 파싱이 가장 까다로웠습니다.
- 청킹 임계값 0.6을 고정값으로 썼습니다. 문체나 문단 복잡도에 따라 바꿨다면 더 정교하게 나눌 수 있었을 것입니다.
