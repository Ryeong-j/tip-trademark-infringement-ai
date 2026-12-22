# legal-rag-pipeline — 상표 판결문 요지집 PDF를 판례 검색 DB로 만드는 법률 RAG 파이프라인

> 👤 담당: 정성령 (LLM Engineer — Legal Data & RAG) · 🏫 MS AI School 8기 3차 프로젝트 TIP의 판례 데이터 파트 · ↩️ [프로젝트 전체 README](../README.md)

## 프로젝트 소개

상표 침해 분석 보고서는 "어떤 판례에 비추어 유사하다고 보는가"라는 법적 근거가 있어야 설득력이 생깁니다.
그런데 판례 원천 자료인 「상표 판결문 요지집」 PDF는 표(등록상표·선사용상표 이미지, 심판·소송 사건번호, 지정상품)와 판결 본문이 섞여 있고, 표 안 글자는 OCR이 필요한 비정형 문서입니다.
이 파이프라인은 PDF를 **파싱 → 정제 → 의미 단위 청킹 → 법리 메타데이터 태깅 → 임베딩 → pgvector 적재**까지 처리해 판례 벡터 DB(`tbl_precedent`)를 만듭니다.
그 위에서 **사건 특성(외관·호칭·관념 점수)에 맞춘 법률 검색 쿼리 생성과 하이브리드 검색**, **LLM 판사의 판례 적합성 검증**까지 단계별 스크립트로 구현했습니다.

## 파이프라인 구조

```mermaid
flowchart LR
    PDF["상표 판결문 요지집 PDF<br/>(22·24·25호)"] --> S0["step0 파싱<br/>PyMuPDF + Tesseract OCR"]
    S0 -->|"step0_parsing.json<br/>+ 상표 이미지 PNG"| S1["step1 정제<br/>법률 문서 클렌징"]
    S1 -->|"step1_cleansing.json"| S2["step2 시맨틱 청킹<br/>topic·HML 태깅"]
    S2 -->|"step2_semantic_chunking_final.json"| S3["step3 임베딩<br/>text-embedding-3-large"]
    S3 -->|"step3_embedding_final.npz"| S4["step4 DB 적재"]
    S4 --> DB[("PostgreSQL + pgvector<br/>tbl_precedent")]
    IN["앙상블 모델 출력<br/>상표명·지정상품·가중치·점수·시각 묘사"] --> S5["step5 쿼리 생성 +<br/>하이브리드 검색"]
    DB --> S5
    S5 -->|"step5_final5.json"| S6["step6 LLM 판례 검증<br/>approve / rewrite / web_search"]
    S6 -->|"step6_final.json"| OUT["보고서 생성에 쓸 판례"]
```

## 단계별 설명

| 단계 | 파일 | 입력 → 출력 | 하는 일 |
|:---:|---|---|---|
| 0 | `step0_parsing.py` | 요지집 PDF → `step0_parsing.json`, `step0_parsing_image/` | 표·본문 분리 파싱, 사건번호 이력·업종·상표 이미지 추출 |
| 1 | `step1_cleansing.py` | `step0_parsing.json` → `step1_cleansing.json` | OCR 노이즈 제거, 띄어쓰기·법률 용어 교정 |
| 2 | `step2_semantic_chunking_final.py` | `step1_cleansing.json` → `step2_semantic_chunking_final.json` | 문장 임베딩 기반 시맨틱 청킹 + 구조 규칙, `topic`·HML 패턴 태깅 |
| 3 | `step3_embedding_final.py` | `step2_…json` → `step3_embedding_final.npz` | 메타데이터 태그를 붙인 청크를 3072차원 벡터로 변환 |
| 4 | `step4_uploadDB_final.py` | `step3_…npz` → `tbl_precedent` | pgvector 확장·테이블 생성 후 배치 적재 |
| 5 | `step5_search_final.py` | 사건 분석 결과 → `step5_final5.json` | 법률 검색 쿼리 5개 생성, HML 가중 하이브리드 검색(상위 50개) |
| 6 | `step6_evaluation_final.py` | `step5_final5.json` → `step6_final.json` | LLM 판사가 후보 판례를 검증해 채택·쿼리 재작성·웹 검색 중 결정 |

### step0. PDF 구조 분석 및 파싱
- 쪽마다 PyMuPDF `find_tables()`로 표를 찾고, 표 밖 본문은 `get_text("dict")`로 바로 뽑습니다. 머리말·꼬리말(위아래 5%)과 표 영역 안 글자는 본문에서 뺍니다.
- 표는 이미지로 렌더링해 Tesseract OCR(`kor+eng`)로 읽고, '선사용·사용상품·사용상표' 키워드나 표 너비로 **2열 표 / 3열 표**를 자동 판별해 열을 나눕니다. 각 칸은 4배 확대와 흑백 이진화 후 다시 OCR합니다.
- 사건번호 열에서 `2019후10418` 같은 사건번호를 정규식으로 모두 뽑아 **심판 → 특허법원 → 대법원 이력(`ruling_history`)**으로 저장하고, 마지막 번호를 대표 사건번호(`master_case_id`)로 씁니다.
- 등록상표·선사용상표 열 안의 이미지(30px 이상)는 `{호}_{사건번호}_p{쪽}_{등록상표|선사용상표}.png`로 저장하고, 각 상표 열 아래쪽 글자에서 '제n류' 패턴이나 상품 키워드로 지정상품(업종)을 뽑습니다.
- 본문은 '1. … 경위/사실/배경/개요' 같은 장 제목이 나온 뒤부터 `raw_text`에 모읍니다. PDF 세 개는 `multiprocessing.Pool`로 병렬 처리합니다.

### step1. 법률 문서 특화 정제
- URL, 제어 문자가 섞인 단어, 깨진 한글이 든 단어, 의미 없는 영문 조각·짧은 숫자·기호 덩어리 같은 **OCR 노이즈를 단어 단위로 제거**합니다.
- 쪽 번호(`- 730 -`), 반복 기호, `(213)`·`(R)` 같은 괄호 조각을 지우고 허용 문자(한글·영문·숫자·기본 문장부호·①~⑳)만 남깁니다.
- 한 글자씩 띄어진 고유명사(`우 경 피 엔 제 이`)를 붙이고, 떨어진 조사·어미를 붙이며, `원 고`·`상 표 법` 같은 핵심 법률 용어 띄어쓰기를 바로잡습니다.
- 정제 후 20자 미만인 사건은 건너뛰고, 50건마다 중간 저장합니다.

### step2. 하이브리드 청킹과 상표법 메타데이터
- **문장 분리**: 날짜(`2023. 1. 5.`)와 법조문(`제34조 제1항`)의 마침표·공백이 문장 경계로 잘리지 않게 보호한 뒤 문장을 나눕니다.
- **시맨틱 분할**: 문장마다 Azure OpenAI 임베딩을 구하고, 인접한 2문장 창(window)의 평균 벡터끼리 코사인 유사도가 **0.6 미만**이면서 청크가 300자 이상이면 자릅니다.
- **구조 규칙**: '1.'·'가.' 같은 장·항 머리는 새 청크로 시작하고, 1,000자를 넘기면 자르며, 1,300자에서는 강제로 자릅니다. 장·항 머리로 시작하지 않는 180자 미만 조각과, 앞 45자 안에 '소결·결론·주문·기각한다·이유 없다'가 있는 결론부는 앞 청크에 합칩니다. 임베딩 API가 실패하면 길이 기준 청킹으로 대신합니다.
- **topic 태깅**: 청크 앞 200자에 '관련 법리·판단 기준·상표법 제n조·(대법원 …)'가 있으면 `법리`, 아니면 `본문`으로 나눕니다. 검색 단계에서 일반 법리만 몰려오지 않도록 비율을 조절하는 기준이 됩니다.
- **HML 패턴**: 관념(C)·외관(V)·호칭(P) 키워드를 세되, 키워드부터 90자 안에 '않다·어렵다·차이·없다' 같은 부정·차이 표현이 있으면 빼고 셉니다. 3회 이상 H, 1회 이상 M, 없으면 L로 바꿔 `MHM`처럼 C-V-P 순서의 3글자 패턴을 붙입니다.

### step3. 청크 임베딩
- 청크 앞에 `{사건번호} {topic} {HML}` 태그를 붙여 `text-embedding-3-large`(3072차원)로 16개씩 묶어 임베딩합니다. 실패하면 최대 10번까지 간격을 늘려 다시 시도하고, 차원이 3072가 아니면 실패로 처리합니다.
- 벡터와 DB 컬럼에 맞춘 메타데이터 9개(`chunk_id`, `case_id`, `file_name`, `start_page`, `chunk_index`, `topic`, `hml_pattern`, `ruling_history`, `text`)를 `.npz` 하나로 묶습니다.

### step4. PostgreSQL + pgvector 적재
- SQLAlchemy로 `CREATE EXTENSION IF NOT EXISTS vector`와 `tbl_precedent` 테이블 생성을 확인한 뒤, 50건마다 커밋하며 적재합니다.
- 주요 컬럼: `case_id`, `file_name`, `start_page`, `chunk_index`, `content`, `content_vec VECTOR(3072)`, `topic`, `hml_pattern`, `ruling_history`.

### step5. 법률 특화 쿼리 생성과 하이브리드 검색
- **쿼리 생성**: 앙상블 모델 출력(상표명, 지정상품, 시각적 묘사, 요소별 가중치·점수)을 받아 Azure OpenAI GPT(기본 배포 이름 `gpt-4o`)가 변리사 관점의 검색 쿼리 5개를 JSON으로 만듭니다. 판례에는 특정 브랜드명이나 '유사도 0.8' 같은 수치가 나오지 않으므로 **상표명과 수치는 쿼리에서 금지**하고, '요부·식별력의 우위·출처 혼동' 같은 법리 용어로 상황을 추상화하게 했습니다.
- **타깃 HML**: 사건의 관념·외관·호칭 점수를 0.8 이상 H, 0.4 이상 M, 그 밖은 L로 바꿔 판례와 같은 형식의 패턴을 만듭니다.
- **하이브리드 점수**: `코사인 유사도 × 1.2(HML 패턴 일치 시) × 0.5(본문 청크가 판결·선고·법조문 나열 위주일 때)`
- **법리:본문 비율**: 쿼리마다 `법리` 청크 8개와 `본문` 청크 12개(4:6)를 가져온 뒤, 중복을 없애고 점수순 상위 50개를 남깁니다.

### step6. LLM 판사의 판례 적합성 검증 (Corrective RAG)
- 상위 25개 후보(각 500자, topic·HML 표시)를 GPT(기본 배포 이름 `gpt-4o`, temperature 0)에 주고, Pydantic `JudgeDecision` 구조화 출력으로 `approve` / `rewrite` / `web_search` 중 하나를 고르게 합니다.
- 채택할 때는 판례 인덱스와 채택 근거를 같은 순서로 받아 짝을 맞추고, 범위를 벗어난 인덱스는 건너뜁니다. 프롬프트로 법리 4 : 본문 6 비율로 섞어 채택하도록 지시합니다.
- 쿼리 재작성·웹 검색 횟수를 상태값으로 세어 둘 다 3회에 이르면 현재 후보 상위 10개로 강제 승인하고, LLM 호출이 실패해도 상위 5개로 진행해 파이프라인이 멈추지 않게 했습니다.

## 입력 데이터

- 「상표 판결문 요지집」 **22호·24호·25호** PDF를 씁니다. 원문 PDF와 거기서 뽑은 상표 이미지는 **저장소에 포함하지 않습니다**.
- `step0_parsing.py`의 `TARGET_CONFIG`에 파일 이름과 판결 요지가 시작되는 쪽 번호가 정해져 있습니다. PDF를 이 폴더에 같은 이름으로 두거나, `TARGET_CONFIG`를 고쳐서 씁니다.

  | 파일 이름 | 파싱 시작 쪽 |
  |---|:---:|
  | `10.상표판결문요지집 22호.pdf` | 63 |
  | `23.상표판결문요지집 24호.pdf` | 47 |
  | `17.상표판결문요지집 25호.pdf` | 47 |

## 실행 방법

### 1) 준비
```bash
cd legal-rag-pipeline
pip install -r requirements.txt
```
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)과 한국어(`kor`) 언어 데이터를 설치합니다. 기본 경로는 `C:/Program Files/Tesseract-OCR/tesseract.exe`이고, 다른 곳에 설치했다면 `TESSERACT_CMD` 환경변수로 경로를 지정합니다.
- step4~step5에는 pgvector 확장을 쓸 수 있는 PostgreSQL이 필요합니다.
- 환경변수는 이 폴더의 `.env`(저장소에 올리지 않음) 또는 셸 환경변수로 넣습니다. 스크립트가 `python-dotenv`로 읽습니다.

### 2) 환경변수 (이름만 표기)

| 환경변수 | 쓰는 단계 | 설명 |
|---|---|---|
| `TESSERACT_CMD` | step0 | Tesseract 실행 파일 경로 (선택) |
| `AZURE_EMBEDDING_ENDPOINT` | step2, step3, step5 | Azure OpenAI 임베딩 엔드포인트 (아래 주의 참고) |
| `AZURE_EMBEDDING_API_KEY` | step2, step3, step5 | 임베딩 API 키 |
| `AZURE_EMBEDDING_DEPLOYMENT_NAME` | step2, step5 | 임베딩 배포 이름 (step5 기본값 `text-embedding-3-large`) |
| `DATABASE_URL` | step4, step5 | PostgreSQL 접속 URL (SQLAlchemy 형식) |
| `AZURE_OPENAI_ENDPOINT` | step5 | 쿼리 생성용 Azure OpenAI 엔드포인트 |
| `AZURE_OPENAI_API_KEY` | step5 | 쿼리 생성용 API 키 |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | step5 | 쿼리 생성 모델 배포 이름 (기본값 `gpt-4o`) |
| `AZURE_JUDGE_API_ENDPOINT` | step6 | 판례 검증용 Azure OpenAI 엔드포인트 |
| `AZURE_JUDGE_API_KEY` | step6 | 판례 검증용 API 키 |
| `AZURE_JUDGE_DEPLOYMENT_NAME` | step6 | 판례 검증 모델 배포 이름 (기본값 `gpt-4o`) |

> **주의**: `AZURE_EMBEDDING_ENDPOINT`는 단계마다 기대하는 형식이 다릅니다. step2·step5는 리소스 엔드포인트(`https://<리소스>.openai.azure.com`)를 받아 배포 이름과 API 버전을 붙이고, step3은 이 값을 **임베딩 요청 전체 URL**(`…/openai/deployments/<배포 이름>/embeddings?api-version=…`)로 그대로 씁니다. step3을 실행할 때는 값을 전체 URL로 바꿔 주세요.
>
> 본 시스템(`src/`)은 DB 주소를 `DB_URL`로 읽고, 이 파이프라인은 `DATABASE_URL`로 읽습니다.

### 3) 실행 순서
step1 이후 스크립트는 입력·출력 파일을 현재 폴더 기준 상대경로로 다루므로 **`legal-rag-pipeline/` 안에서** 실행합니다.

```bash
python step0_parsing.py                  # PDF → step0_parsing.json, step0_parsing_image/
python step1_cleansing.py                # → step1_cleansing.json
python step2_semantic_chunking_final.py  # → step2_semantic_chunking_final.json
python step3_embedding_final.py          # → step3_embedding_final.npz
python step4_uploadDB_final.py           # → tbl_precedent 적재
python step5_search_final.py             # 예시 사건으로 검색 → step5_final5.json
python step6_evaluation_final.py         # step5 결과 검증 → step6_final.json
```
- step5·step6의 `__main__`에는 시연용 예시 입력(상표명 `AURORA`, 지정상품 고급 손목시계, 문자 왼쪽에 나선형 도형)이 들어 있습니다. 실제 사건은 `TrademarkSituationalSearch.hybrid_search()`에 앙상블 출력 딕셔너리를 넘겨 실행합니다.
- 단계별 중간 산출물(`step*.json`, `*.npz`, `step0_parsing_image/`)과 원문 PDF는 `.gitignore`로 저장소에서 뺐습니다.

## 결과 (`results/`)

`results/`에는 단일 예시 사건을 돌린 출력이 들어 있습니다. 정량 평가(Recall@k 등) 결과가 아니라 **동작 확인용 예시**입니다.

**`step6_final.json` — LLM 판사 검증 결과**
- `grading_decision`: `approved`, `is_precedent_exists`: `true`
- 채택 판례 **5건**: `법리` 2건 + `본문` 3건 → 프롬프트에서 지정한 법리 4 : 본문 6 비율과 같습니다.
- 채택 판례의 하이브리드 점수 범위: **0.490 ~ 0.561**. 출처는 요지집 22호(1건)·24호(3건)·25호(1건)입니다.

| 사건번호 | 사건 이력 | topic | HML(C-V-P) | 점수 |
|---|---|:---:|:---:|:---:|
| 2019후10418 | 2017당1445 → 2019후10418 | 본문 | MHM | 0.561 |
| 2022허2714 | 2020당2385 → 2022허2714 | 본문 | HMH | 0.546 |
| 2022허2707 | 2020당2384 → 2022허2707 | 본문 | MHH | 0.526 |
| 2023후10682 | 2021원1695 → 2022허5768 → 2023후10682 | 법리 | HHM | 0.505 |
| 2021후10039 | 2018당4332 → 2020허1137 → 2021후10039 | 법리 | MHH | 0.490 |

각 판례에는 LLM이 남긴 채택 근거(`judge_reasoning`)가 붙어 있습니다. 예: 결합상표에서 도형·문자 부분의 상대적 식별력 판단, 요부 판단 법리 등.

**`step5_search_final.json` — 쿼리 생성 예시**
- 다른 예시 사건(이중 원형 안의 사이렌 도형 상표)에 대해 만든 검색 전략과 법리 쿼리 5개가 들어 있습니다.
- 현재 `step5_search_final.py`와 출력 형식이 다른(쿼리마다 `priority`·`type`이 붙은) 이전 버전에서 저장된 파일이며, `results` 목록은 비어 있습니다.

## 본 시스템(`src/`)과의 연결

이 파이프라인이 만든 `tbl_precedent`를 본 시스템의 판례 RAG가 그대로 조회합니다. 통합된 `src/`에는 아래 로직이 같은 형태로 들어 있습니다.

| legal-rag-pipeline | 본 시스템 `src/` |
|---|---|
| step2·step4: `topic`, `hml_pattern`을 붙여 `tbl_precedent`에 적재 | `tools/vector_store.py` `search_precedent()`가 같은 테이블·컬럼을 조회 |
| step5: HML 1.2배·본문 노이즈 0.5배·법리/본문 분리 검색 SQL | `tools/vector_store.py` `search_precedent()`의 SQL |
| step5: `_score_to_hml()` | `utils/format.py` `score_to_hml()` |
| step5: 상표명·수치를 금지한 쿼리 생성 프롬프트 | `configs/prompts.yaml`의 `query_generation` |
| step5: 법리 비율 0.4, 쿼리당 20개, 상위 50개 | `configs/model_config.yaml`의 `precedent.legal_ratio`, `top_k` / `services/precedent.py` |
| step6: `JudgeDecision`(approve·rewrite·web_search), 재시도 각 3회 | `model/schema.py` `JudgeDecision`, `services/precedent.py` `grade_precedents()` |

## 한계와 개선 방향 (발표 회고 기준)
- 스캔본·비정형 표가 섞인 PDF라 OCR 기반 표 유형 판별과 정교한 파싱이 가장 까다로웠습니다.
- 시맨틱 청킹의 유사도 임계값(0.6)을 고정값으로 썼습니다. 문체나 문단 복잡도에 따라 임계값을 바꿨다면 더 정교한 청킹이 가능했을 것입니다.
