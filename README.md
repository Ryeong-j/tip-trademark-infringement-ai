# TIP (Trademark Infringement Protector) — 상표권 침해 자동 모니터링 및 법리 기반 침해 분석 AI 시스템

<p align="center">
  <img src="assets/logo.png" alt="TIP 로고" width="180" />
</p>

> 🏆 MS AI School 8기 Final AI Project **우수상** (3차 프로젝트 2등) · 📅 2026년 2월, 약 20일 (성과공유회 2026-02-26) · 🏫 Microsoft AI School 8기 3차 프로젝트 · 👥 팀 TIP(팁) 6명

## 프로젝트 소개

상표권 침해는 똑같은 상표뿐 아니라 **외관·호칭·관념 중 하나라도 비슷해 소비자가 출처를 혼동할 수 있는** 상표에서도 성립합니다.
하지만 온라인에 쏟아지는 상품을 사람이 일일이 비교하고, 판례를 찾아 침해 분석 보고서를 쓰는 데에는 시간과 일관성의 한계가 있습니다.
TIP은 수집한 상표와 보호 상표를 1:1로 비교해 **외관·호칭·관념 유사도를 병렬로 계산**하고, 식별력 법리(요부 관찰·전체 관찰)를 반영한 **앙상블로 침해 위험도를 판정**합니다.
위험군으로 판정되면 **판례 RAG**로 법적 근거를 찾아 검증하고, 파인튜닝한 sLLM이 쓴 보고서를 LLM이 다시 평가한 뒤 담당 변리사에게 **이메일로 자동 발송**합니다.
전체 흐름은 LangGraph로 구성했으며, 판례 검색과 보고서 품질에 자기 교정(Corrective RAG) 루프를 두었습니다.

## 주요 기능

- **1차 후보 필터링**: 보호 상표마다 상표명 벡터 또는 이미지 벡터의 코사인 유사도가 0.7 이상이고 상품류 코드가 겹치는 수집 상표만 pgvector에서 조회합니다. 이미 위험군으로 저장된 쌍은 건너뜁니다.
- **3-Track 유사도 분석 (병렬 실행)**
  - 외관: 사전 계산한 상표 이미지 벡터(ResNet50 기반) 간 코사인 유사도
  - 호칭: GPT-5.1-chat 음역 변환 → `g2pk` 표준 발음 → 자모 분해 점수·Jaro-Winkler·Partial Ratio를 단어 길이에 따라 다른 비율로 조합(3-Tier Decision Logic)
  - 관념: GPT-5.1-chat Vision으로 두 상표 이미지를 묘사 → `text-embedding-3-large` 임베딩 → 코사인 유사도
- **법리 반영 앙상블**: 점수를 구간별 선형 보정(Piecewise Linear)하고, 특허청 거절 사유 사례를 벡터 검색해 참고 자료로 쓰면서 GPT-5.1-chat이 요소별 식별력 등급(1~5)을 매겨 가중치로 바꿉니다. 식별력이 강하고 유사도가 높은 요소가 있으면 그 점수를 채택(요부 관찰)하고, 없으면 가중 RMS로 종합(전체 관찰)해 H(≥0.70)·M(≥0.55)·L(≥0.40)·Safe로 분류합니다.
- **Corrective RAG 판례 검색**: 상표명과 수치를 뺀 법리 용어 중심 쿼리 생성 → 사건의 관념·외관·호칭 패턴(HML)이 같은 판례에 가중치를 주는 하이브리드 검색 → GPT-5.1-chat이 적합성을 판정해 승인·쿼리 재작성·법령정보센터 Open API 웹 검색 중 선택(각 최대 3회)
- **보고서 생성·평가**: Azure ML에서 vLLM으로 서빙한 Qwen2.5-7B 파인튜닝 모델이 보고서를 쓰고, GPT-5.1-chat이 0~100점으로 평가합니다. 70점 미만이면 피드백을 반영해 다시 생성합니다(최대 3회).
- **이메일 발송**: 승인된 보고서를 보호 상표 단위로 묶어 상표 이미지를 본문에 넣은 HTML 메일로 보냅니다.

<p align="center">
  <img src="assets/email-report-1.PNG" alt="이메일 보고서 예시" width="720" />
</p>

## 시스템 구조

```mermaid
flowchart TD
    subgraph OFFLINE["판례 DB 구축 — legal-rag-pipeline/ (정성령)"]
        PDF["상표 판결문 요지집 PDF"] --> P0["파싱·OCR"] --> P1["정제"] --> P2["시맨틱 청킹<br/>topic·HML 태깅"] --> P3["임베딩<br/>text-embedding-3-large"] --> PDB[("tbl_precedent<br/>pgvector")]
    end
    subgraph BATCH["일일 배치 — src/main.py + LangGraph"]
        DB[("PostgreSQL + pgvector<br/>보호 상표 · 수집 상표")] -->|"상표명·이미지 벡터 1차 필터"| START["start"]
        START --> VIS["visual_similarity"]
        START --> PHO["phonetic_similarity"]
        START --> CON["conceptual_similarity"]
        VIS --> ENS["ensemble_model<br/>보정 · 식별력 가중 · 위험도"]
        PHO --> ENS
        CON --> ENS
        ENS -->|"Safe"| STOP1(["종료"])
        ENS -->|"H / M / L"| SAVE["save_risk"]
        SAVE --> GQ["generate_query"] --> RET["retrieve_precedents"] --> GRD{"grade_precedents"}
        GRD -->|"rewrite"| GQ
        GRD -->|"web_search"| WEB["web_search<br/>법령정보센터 API"] --> GRD
        GRD -->|"approved"| REP["generate_report<br/>Qwen2.5-7B · vLLM"] --> EVA{"evaluate_report"}
        EVA -->|"70점 미만"| REP
        EVA -.->|"재생성 한도 도달"| GQ
        EVA -->|"승인"| MAIL["보호 상표별 HTML 메일 발송"]
    end
    PDB -.->|"판례 벡터 검색"| RET
```

원본 README의 워크플로 그림입니다.

<p align="center">
  <img src="assets/rag.PNG" alt="TIP LangGraph 워크플로" width="720" />
</p>

### LLM 역할 구성

| 역할 | 모델 | 쓰는 곳 |
|---|---|---|
| 판정·평가 | GPT-5.1-chat (Azure OpenAI, Structured Output) | 판례 적합성 검증, 보고서 평가, 식별력 등급 평가 |
| Vision·변환 | GPT-5.1-chat | 관념용 이미지 묘사, 호칭용 음역 변환 |
| 쿼리 생성 | GPT-4o / GPT-4o-mini | 판례 검색 쿼리 / 거절 사유 검색 쿼리 |
| 보고서 작성 | Qwen2.5-7B 파인튜닝 (vLLM, Azure ML 엔드포인트) | 침해 분석 보고서 |
| 임베딩 | text-embedding-3-large | 관념 유사도, 판례·거절 사유 검색 |

## 기술 스택

| 분류 | 기술 |
|---|---|
| 오케스트레이션 | LangGraph (StateGraph, 병렬 fan-out, 조건부 라우팅), LangChain |
| LLM | Azure OpenAI (GPT-5.1-chat, GPT-4o, GPT-4o-mini), Qwen2.5-7B + vLLM |
| 임베딩 | text-embedding-3-large, jina-embeddings-v3 파인튜닝(상표명 벡터, 수집 단계에서 사전 계산) |
| 데이터베이스 | PostgreSQL + pgvector, asyncpg |
| 한국어 처리 | g2pk, python-mecab-ko, jamo, rapidfuzz |
| 설정·검증 | Pydantic v2, PyYAML + Jinja2 프롬프트 템플릿 (`src/configs/`) |
| 판례 데이터 처리 | PyMuPDF, Tesseract OCR, SQLAlchemy + pgvector (`legal-rag-pipeline/`) |
| 인프라 | Docker (MeCab-ko·Java 11 포함 실행 환경), Azure ML Compute Cluster·Schedule |
| 테스트 | pytest (단위·통합·E2E) |

## 결과

| 항목 | 결과 | 근거 |
|---|---|---|
| 수상 | MS AI School 8기 Final AI Project **우수상** (3차 프로젝트 2등) | 상장 (`assets/award.jpg`) |
| 앙상블 모델 튜닝 전후 (테스트 데이터셋 299쌍: 판례-유사 123 · 판례-비유사 76 · Easy Negative 100) | **Recall 91.8%** (+11.5%p) · **Accuracy 80.7%** (+6.7%p) · **AUC 0.857** (+0.064) | 발표자료 64·65쪽 |
| 호칭 모델 (Golden Set 49건) | Accuracy 51.0% → 70.67% · Recall 80.33% → 91.80% (기존 문자열 기반 대비) | 발표자료 48쪽 |
| 외관 백본 선정 | ResNet50 약 92% vs EfficientNet-B0 87% | 발표자료 32쪽 |
| 상표명 임베딩 (jina-embeddings-v3, MNRL 파인튜닝) | Accuracy 85% → 93% | 원본 저장소 README |
| 판례 RAG 검증 예시 | LLM 판사가 후보 중 5건 채택 (법리 2 · 본문 3) | [`legal-rag-pipeline/results/`](legal-rag-pipeline/README.md#결과-results) |

## 나의 역할 (정성령)

**LLM Engineer — Legal Data & RAG.** 보고서의 법적 근거가 되는 **판례 데이터 파트**를 맡아, 판결문 PDF에서 검색 가능한 판례 벡터 DB를 만들고 법률 특화 검색·검증 로직을 설계했습니다. 직접 작성한 코드는 [`legal-rag-pipeline/`](legal-rag-pipeline/)에 있습니다.

- **판례 PDF 파싱 (OCR & Parsing)**: 「상표 판결문 요지집」 PDF에서 PyMuPDF로 본문을 뽑고, 표는 Tesseract OCR을 함께 써서 2열/3열 표 유형을 자동 판별해 사건번호 이력(심판 → 특허법원 → 대법원), 지정상품, 상표 이미지를 구조화했습니다.
- **법률 문서 전처리**: OCR 노이즈 제거, 띄어쓰기·법률 용어 교정, 날짜·법조문 마침표 보호 등 판결문 전용 정제 로직을 구현했습니다.
- **하이브리드 청킹과 메타데이터**: 문장 임베딩 유사도(임계값 0.6)와 장·항 구조 규칙을 결합한 청킹, 청크별 `법리`/`본문` 분류와 관념·외관·호칭 HML 패턴 태깅을 만들었습니다.
- **임베딩·적재**: `text-embedding-3-large`(3072차원)로 임베딩해 PostgreSQL + pgvector `tbl_precedent`에 적재했습니다.
- **법률 특화 검색 쿼리와 RAG 고도화**: 상표명·수치를 금지하고 법리 용어로 상황을 추상화한 쿼리 생성 프롬프트, HML 패턴 일치 1.2배·절차 나열 본문 0.5배·법리:본문 4:6 비율의 하이브리드 검색, LLM 판사 검증 프로토타입을 구현했습니다.

이 로직은 본 시스템에 통합되어 `src/tools/vector_store.py`(판례 검색 SQL), `src/utils/format.py`(`score_to_hml`), `src/configs/prompts.yaml`(`query_generation`), `src/model/schema.py`(`JudgeDecision`)에서 같은 형태로 쓰입니다. 자세한 대응 관계는 [legal-rag-pipeline/README.md](legal-rag-pipeline/README.md#본-시스템src과의-연결)에 정리했습니다.

> 유사도 모델, 앙상블, LangGraph 워크플로 통합, sLLM 파인튜닝, 배포 등 `src/`의 나머지 부분은 다른 팀원이 담당했습니다. 아래 [팀 & 크레딧](#팀--크레딧)을 참고해 주세요.

## 폴더 구조

```
tip-trademark-infringement-ai/
├── src/
│   ├── main.py              # 배치 진입점: 후보 조회 → 쌍마다 그래프 실행 → 메일 발송
│   ├── container.py         # LLM·임베딩·vLLM·VectorStore 싱글톤 DI 컨테이너
│   ├── configs/             # model_config.yaml(임계값·재시도), prompts.yaml(Jinja2 프롬프트)
│   ├── graph/               # workflow.py(StateGraph), state.py, nodes/(유사도·판례·보고서·웹검색 노드)
│   ├── services/            # 외관·호칭·관념 점수, 앙상블, 판례 RAG, 보고서, 메일 발송
│   ├── tools/               # vector_store.py(pgvector 조회), web_search.py(법령정보센터 Open API)
│   ├── model/schema.py      # Pydantic 스키마 (상표, 판례, JudgeDecision, EvaluationResult 등)
│   └── utils/               # DB 풀, 포맷·발음 변환, LLM 호출, 로거
├── legal-rag-pipeline/      # [정성령] 판례 PDF → 판례 벡터 DB 구축 및 검색·검증 (step0~step6)
├── tests/                   # 단위 / 통합 / E2E 테스트
├── assets/                  # README 이미지
├── Dockerfile               # Azure ML 실행 환경 이미지 (MeCab-ko, Java 11, Python 의존성)
└── requirements.txt
```

## 실행 방법

### 본 시스템 (`src/`)
```bash
pip install -r requirements.txt
# MeCab-ko·mecab-ko-dic 설치와 NLTK cmudict 다운로드가 필요합니다 (Dockerfile 참고)
python -m src.main
```

필요한 환경변수(이름만 표기, 값은 `.env` 또는 실행 환경에 설정):

| 용도 | 환경변수 |
|---|---|
| DB | `DB_URL` |
| Azure OpenAI | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` |
| vLLM (Qwen2.5-7B) | `VLLM_API_URL`, `VLLM_API_KEY` |
| 메일 발송 | `SMTP_SERVER`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` |
| 법령정보센터 Open API | `OPEN_API_USER_ID`, `OPEN_API_SEARCH_URL`, `OPEN_API_SERVICE_URL` |

- Azure OpenAI 리소스에 `gpt-5.1-chat`, `gpt-4o`, `gpt-4o-mini`, `text-embedding-3-large` 배포가 있어야 합니다(`src/container.py`에 배포 이름이 고정). vLLM 엔드포인트는 모델 이름 `trademark-analysis`로 호출합니다.
- DB에는 보호 상표·수집 상표·침해 위험·거절 사유·판례(`tbl_precedent`) 테이블이 있어야 합니다. 판례 테이블은 [`legal-rag-pipeline`](legal-rag-pipeline/README.md)으로 만듭니다.
- `Dockerfile`은 Azure ML 작업용 실행 환경 이미지이며 코드 복사나 실행 명령은 들어 있지 않습니다. Azure ML 작업·스케줄 정의 파일(`job.yaml`, `pipeline-job.yaml`, `schedule.yaml`)은 원본 저장소에서도 `.gitignore` 대상이라 포함되어 있지 않습니다.

### 테스트
```bash
pip install pytest pytest-asyncio
pytest tests
```
`tests/integration/`은 `.env`를 읽어 실제 DB·API에 연결하므로 환경변수가 필요합니다.

### 판례 DB 구축 (`legal-rag-pipeline/`)
단계별 실행 순서와 환경변수는 [legal-rag-pipeline/README.md](legal-rag-pipeline/README.md#실행-방법)를 참고하세요.

## 팀 & 크레딧

| 이름 | 역할 (발표자료 8쪽 · 원본 README 기준) |
|---|---|
| 성*훈 | PM / AI Core — 프로젝트 총괄·일정 관리, 상표 탐지·크롭 모델, 최종 위험도 앙상블 모델 설계 |
| 이*엽 | Data Engineer — 상표 데이터 수집 파이프라인, 데이터 스케줄링, 수집 데이터 전처리·적재 |
| 임*영 | AI Modeling (Vision & Concept) — 외관 유사도·관념 유사도 모델, 상표 이미지 특징 벡터화 |
| 정*희 | AI Modeling (Phonetic) — 호칭 유사도 모델, 한국어 발음 변환·음운 분석 로직 |
| 배*현 | LLM Engineer (RAG & DB Arch) — RAG 아키텍처·DB 설계, 보고서 생성 파이프라인, 임베딩·sLLM 파인튜닝, 소스 코드 통합·배포 |
| **정성령** | **LLM Engineer (Legal Data & RAG) — 판례 데이터 추출·구조화(PDF Parsing), 법률 특화 검색 쿼리 생성 및 RAG 고도화, 판례 데이터 전처리** |

- 원본 저장소: [jaehyeon0420/tip-project](https://github.com/jaehyeon0420/tip-project) (배*현). 이 저장소는 원본을 커밋 기록째 가져와 정성령 담당 코드(`legal-rag-pipeline/`)와 문서를 더한 것입니다.
- `assets/`의 이미지는 원본 저장소의 것을 그대로 썼습니다.
- 라이선스: 원본 저장소에 별도 라이선스가 명시되어 있지 않습니다.
