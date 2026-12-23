"""step1: step0에서 뽑은 판례 본문의 OCR 노이즈를 지우고 띄어쓰기를 바로잡습니다.

입력: step0_parsing.json
출력: step1_cleansing.json (판례별 cleansed_text와 step0 메타데이터)
"""
import json
import os
import re

# ===== 설정 =====
INPUT_FILE = 'step0_parsing.json'
OUTPUT_FILE = 'step1_cleansing.json'
SAVE_EVERY = 50         # 이 건수마다 중간 저장
MIN_TEXT_LENGTH = 20    # 정제 결과가 이보다 짧으면 버림


def fix_spacing_errors(text):
    """명백한 띄어쓰기 오류만 수정"""

    # 1) 한글 2글자 이상 + 공백 + 조사 → 붙이기
    text = re.sub(r'([가-힣]{2,})\s+([이가은는을를에의와과도만도])\b', r'\1\2', text)

    # 2) 동사 어간 + 공백 + 어미 → 붙이기
    text = re.sub(r'([가-힣])\s+([가-힣]{2,}[자다요며])\b', r'\1\2', text)

    # 3) 숫자 + 공백 + 조사/단위 → 붙이기
    text = re.sub(r'(\d)\s+([조항호년월일원])\b', r'\1\2', text)

    # 4) 한글 1글자 + 공백 + 한글 2글자 (동사/형용사) → 붙이기
    text = re.sub(r'([가-힣])\s+([가-힣]{2}(?:성|다|함|로|히))\b', r'\1\2', text)

    # 5) 법률 핵심 용어 띄어쓰기 교정
    text = re.sub(r'원\s+고\b', '원고', text)
    text = re.sub(r'피\s+고\b', '피고', text)
    text = re.sub(r'법\s+원\b', '법원', text)
    text = re.sub(r'상\s+표\s+법\b', '상표법', text)
    text = re.sub(r'등\s+록\b', '등록', text)
    text = re.sub(r'심\s+판\b', '심판', text)
    text = re.sub(r'특\s+허\b', '특허', text)

    return text


def ultra_clean_legal_text(text):
    """법률 문서용 노이즈 정제: URL·제어 문자·깨진 글자·OCR 파편을 지우고 띄어쓰기를 바로잡는다."""
    if not text:
        return ""

    # ========================================
    # PHASE 1: URL 제거 (검색 오염 방지)
    # ========================================
    # www.kipo.go.kr, https://... 등 제거
    text = re.sub(r'https?://[^\s]+|www\.[^\s]+', ' ', text)

    # ========================================
    # PHASE 2: 제어 문자 덩어리 완전 제거
    # ========================================
    # \u0000-\u001f (제어문자), \u007f-\u009f (확장 제어), \ufffd (대체문자)
    control_char_pattern = r'[\u0000-\u001f\u007f-\u009f\ufffd]'

    # 제어 문자가 포함된 단어 전체를 삭제
    text = re.sub(r'\S*' + control_char_pattern + r'\S*', ' ', text)

    # ========================================
    # PHASE 3: 깨진 한글 + 이상한 유니코드 덩어리 제거
    # ========================================
    # 법률 문서에 나오지 않는 깨진 한글 + 특수 유니코드
    broken_chars = r'[떋뗟쎧饯긛듇듷ꁓ쇋밓힣꺠뜷싣싋뜯늹땰뒫묋됿댿\u0900-\u097f\u0a80-\u0aff]'

    # 단어 단위로 분석
    words = text.split()
    cleaned_words = []

    for word in words:
        # 깨진 문자 포함 단어 제거
        if re.search(broken_chars, word):
            continue

        # 대문자 3글자 이상 의미 없는 코드 제거 (IMLSOU 등)
        if re.fullmatch(r'[A-Z]{3,}', word):
            continue

        # 의미 없는 영문 조각 제거 (a-z 1~3글자, 대문자 1~2글자)
        # 단, 법률 용어 예외 (No, ID 등)
        if re.fullmatch(r'[a-z]{1,3}|[A-Z]{1,2}', word) and word not in ['No', 'ID']:
            continue

        # 숫자만으로 이루어진 1~2자리 제거 (페이지 번호 파편)
        if re.fullmatch(r'\d{1,2}', word):
            continue

        # 특수기호만으로 이루어진 단어 제거
        if re.fullmatch(r'[^\w가-힣]+', word):
            continue

        # 혼합 노이즈 제거 (예: "213)", "25L", "abYc")
        # 숫자+영문 조합이 4글자 이하인 경우
        if re.fullmatch(r'(?=.*[a-zA-Z])(?=.*\d)[a-zA-Z\d]{1,4}', word):
            continue

        cleaned_words.append(word)

    text = ' '.join(cleaned_words)

    # ========================================
    # PHASE 4: 페이지 번호 및 잔여 노이즈 제거
    # ========================================
    # 페이지 번호 패턴 (- 730 -, -730-)
    text = re.sub(r'\s*-\s*\d+\s*-\s*', ' ', text)

    # 연속된 특수기호 제거 (;;;, :::, ...)
    text = re.sub(r'([^\w가-힣\s])\1{2,}', '', text)

    # 괄호 안 숫자만 있는 경우 제거 (예: "(213)")
    text = re.sub(r'\(\d+\)', '', text)

    # (W), (R) 같은 단일 문자 괄호 제거
    text = re.sub(r'\([A-Z]\)', '', text)

    # ========================================
    # PHASE 5: 띄어쓰기 복원 (매우 보수적)
    # ========================================
    # 1) "우 경 피 엔 제 이" → "우경피엔제이"
    #    (한글 1글자가 4번 이상 연속, 고유명사 패턴)
    text = re.sub(r'(?:([가-힣])\s+){3,}([가-힣])(?=\s|[^\w가-힣]|$)',
                  lambda m: m.group(0).replace(' ', ''), text)

    # 2) 숫자 사이 공백 제거 ("2 0 2 3" → "2023")
    text = re.sub(r'(\d)\s+(?=\d)', r'\1', text)

    # ========================================
    # PHASE 6: 필수 문자만 남기기
    # ========================================
    # 한글, 영문, 숫자, 괄호, 마침표, 쉼표, 따옴표만 허용
    allowed_pattern = r'[^가-힣a-zA-Z0-9\s\(\)\[\]\.\,\:\-\'\"①-⑳]'
    text = re.sub(allowed_pattern, ' ', text)

    # ========================================
    # PHASE 7: 띄어쓰기 교정 (핵심 용어만)
    # ========================================
    text = fix_spacing_errors(text)

    # ========================================
    # PHASE 8: 최종 정리
    # ========================================
    # 연속 공백 제거
    text = re.sub(r'\s+', ' ', text)

    # 마침표 앞뒤 공백 정리
    text = re.sub(r'\s+\.', '.', text)
    text = re.sub(r'\.\s+', '. ', text)

    # 쉼표 앞뒤 공백 정리
    text = re.sub(r'\s+,', ',', text)
    text = re.sub(r',\s+', ', ', text)

    # 괄호 앞뒤 공백 정리
    text = re.sub(r'\s+\)', ')', text)
    text = re.sub(r'\(\s+', '(', text)

    text = text.strip()

    # 너무 짧은 결과는 무효 처리
    if len(text) < MIN_TEXT_LENGTH:
        return ""

    return text


def run_step1_cleansing(input_file, output_file):
    """Step 1: 노이즈 제거 + 띄어쓰기 교정"""
    print("🚀 Step 1 시작: 노이즈 제거 + 띄어쓰기 교정 (1000자 청크 최적화)\n")

    if not os.path.exists(input_file):
        print(f"❌ 에러: {input_file}이 없습니다.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    results = []
    total = len(raw_data)
    skipped = 0

    for i, entry in enumerate(raw_data):
        case_id = entry.get("master_case_id", "N/A")
        industry = entry.get('metadata', {}).get('registered_industry', '분류미상')
        raw_text = entry.get('raw_text', '')

        cleansed = ultra_clean_legal_text(raw_text)

        if cleansed:
            results.append({
                "case_id": case_id,
                "industry": industry,
                "cleansed_text": cleansed,
                "metadata": entry
            })
            print(f"[{i+1}/{total}] ✅ {case_id} ({len(cleansed)}자)")
        else:
            skipped += 1
            print(f"[{i+1}/{total}] ⚠️ {case_id} (건너뜀 - 데이터 부족)")

        # 중간 저장
        if (i + 1) % SAVE_EVERY == 0:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  💾 중간 저장 완료 ({len(results)}건)\n")

    # 최종 저장
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 통계 출력
    print("\n" + "="*60)
    print("🎉 Step 1 완료!")
    print("="*60)
    print("📊 처리 결과:")
    print(f"   - 전체 입력: {total}건")
    print(f"   - 성공 처리: {len(results)}건 ({len(results)/total*100:.1f}%)")
    print(f"   - 건너뜀: {skipped}건")
    print(f"📁 저장 위치: {output_file}")
    print("="*60)


if __name__ == "__main__":
    run_step1_cleansing(INPUT_FILE, OUTPUT_FILE)
