"""step0: 상표 판결문 요지집 PDF에서 판례마다 본문, 표 정보, 상표 이미지를 뽑습니다.

본문은 PyMuPDF로 바로 읽고, 표는 이미지로 렌더링해 Tesseract OCR로 읽습니다.
입력: 이 폴더의 요지집 PDF (파일 이름과 파싱 시작 쪽은 TARGET_CONFIG)
출력: step0_parsing.json (판례별 사건번호 이력·지정상품·본문), step0_parsing_image/ (상표 이미지)
"""
import io
import json
import os
import re
from multiprocessing import Pool, cpu_count

import fitz
import pytesseract
from PIL import Image

# ===== 설정 =====
# Tesseract 실행 파일: TESSERACT_CMD가 있으면 그 값을, 없으면 Windows 기본 설치 경로를 쓴다
pytesseract.pytesseract.tesseract_cmd = os.environ.get("TESSERACT_CMD", r'C:/Program Files/Tesseract-OCR/tesseract.exe')

# 요지집 PDF 파일 이름: 판례가 시작되는 쪽 번호
TARGET_CONFIG = {
    "10.상표판결문요지집 22호.pdf": 63,
    "23.상표판결문요지집 24호.pdf": 47,
    "17.상표판결문요지집 25호.pdf": 47
}

TARGET_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(TARGET_DIR, "step0_parsing_image")
JSON_OUTPUT_FILE = os.path.join(TARGET_DIR, "step0_parsing.json")
MAX_CASES_PER_FILE = None       # 파일당 최대 판례 수 (None이면 제한 없음)

OCR_LANG = 'kor+eng'
OCR_BINARY_THRESHOLD = 160      # 흑백 이진화 기준 밝기 (미만은 검정)
MIN_IMAGE_SIZE = 30             # 가로나 세로가 이보다 작은 이미지(px)는 상표로 보지 않음
CASE_NUMBER_PATTERN = re.compile(r'(\d{4}\s*[허후원당가합나다]\s*\d+)')   # 예: 2019후10418


def setup_env():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)


def get_text_from_roi_ocr(page, rect, psm=6, dpi_scale=4):
    """표 안의 한 영역을 확대·이진화한 뒤 OCR로 읽는다. 실패하면 빈 문자열."""
    try:
        r = fitz.Rect(rect)
        strict_rect = fitz.Rect(r.x0 + 1, r.y0 + 1, r.x1 - 1, r.y1 - 1)
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi_scale, dpi_scale), clip=strict_rect)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert('L')
        img = img.point(lambda x: 0 if x < OCR_BINARY_THRESHOLD else 255)
        text = pytesseract.image_to_string(img, lang=OCR_LANG, config=f'--psm {psm}').strip()
        return text
    except Exception:
        return ""


def detect_table_type(full_text, table_width):
    """선사용 관련 키워드가 있거나 표가 넓으면 3열(등록·선사용·사건), 아니면 2열."""
    if '선사용' in full_text or '사용상품' in full_text or '사용상표' in full_text:
        return "three_column"
    if table_width > 500:
        return "three_column"
    return "two_column"


def extract_industry_from_column(text):
    """OCR한 열 글자에서 지정상품(제n류 …) 부분을 찾는다."""
    if not text or len(text.strip()) < 5:
        return None
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    class_pattern = re.compile(r'제\s*\d+\s*류')
    for i, line in enumerate(lines):
        if class_pattern.search(line):
            industry_lines = lines[i:min(i+5, len(lines))]
            result = ' '.join(industry_lines)
            if len(result) > 10:
                return result
    keywords = ['상품', '서비스', '용품', '제품', '식품', '의류', '화장품', '가구', '소매업', '도소매']
    for i in range(len(lines) // 2, len(lines)):
        line = lines[i]
        if any(kw in line for kw in keywords) and len(line) > 5:
            result = ' '.join(lines[i:min(i+4, len(lines))])
            if len(result) > 10:
                return result
    return ' '.join(lines[-2:]) if len(lines) >= 2 else None


def extract_table_data_adaptive(page, table):
    """표 전체를 한 번 OCR해 유형(2열·3열)을 고른 뒤 열별로 다시 읽는다."""
    tx0, ty0, tx1, ty1 = table.bbox
    table_width = tx1 - tx0
    pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=table.bbox)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert('L')
    img = img.point(lambda x: 0 if x < OCR_BINARY_THRESHOLD else 255)
    full_text = pytesseract.image_to_string(img, lang=OCR_LANG, config='--psm 6')
    table_type = detect_table_type(full_text, table_width)
    if table_type == "two_column":
        return extract_two_column_table(page, table)
    else:
        return extract_three_column_table(page, table)


def extract_two_column_table(page, table):
    tx0, ty0, tx1, ty1 = table.bbox
    table_width = tx1 - tx0
    table_height = ty1 - ty0
    split_x = tx0 + table_width * 0.6
    registered_roi = fitz.Rect(tx0, ty0 + table_height * 0.4, split_x, ty1)
    registered_text = get_text_from_roi_ocr(page, registered_roi)
    case_roi = fitz.Rect(split_x, ty0, tx1, ty1)
    case_text = get_text_from_roi_ocr(page, case_roi, psm=4)
    cases = [re.sub(r'\s+', '', m) for m in CASE_NUMBER_PATTERN.findall(case_text)]
    return {
        "case_numbers": list(dict.fromkeys(cases)),
        "registered_industry": extract_industry_from_column(registered_text),
        "prior_use_industry": None,
        "v_lines": [tx0, split_x, tx1]
    }


def extract_three_column_table(page, table):
    tx0, ty0, tx1, ty1 = table.bbox
    table_width = tx1 - tx0
    table_height = ty1 - ty0
    col1_end = tx0 + table_width * 0.4
    col2_end = tx0 + table_width * 0.75
    registered_text = get_text_from_roi_ocr(page, fitz.Rect(tx0, ty0 + table_height * 0.5, col1_end, ty1))
    prior_use_text = get_text_from_roi_ocr(page, fitz.Rect(col1_end, ty0 + table_height * 0.5, col2_end, ty1))
    case_text = get_text_from_roi_ocr(page, fitz.Rect(col2_end, ty0, tx1, ty1), psm=4)
    cases = [re.sub(r'\s+', '', m) for m in CASE_NUMBER_PATTERN.findall(case_text)]
    return {
        "case_numbers": list(dict.fromkeys(cases)),
        "registered_industry": extract_industry_from_column(registered_text),
        "prior_use_industry": extract_industry_from_column(prior_use_text),
        "v_lines": [tx0, col1_end, col2_end, tx1]
    }


def save_trademark_images_vector(page, doc, table, current_case, v_lines, fname, page_num):
    """표의 상표 열 안에 있는 이미지를 원본 그대로 저장하고 파일 이름을 판례에 기록한다."""
    issue_match = re.search(r'(\d+)호', fname)
    issue_num = issue_match.group(1) + "호" if issue_match else "unknown"
    master_id = current_case["master_case_id"]
    tx0, ty0, tx1, ty1 = table.bbox
    for col_idx in range(len(v_lines) - 2):
        img_prefix = "등록상표" if col_idx == 0 else "선사용상표"
        col_rect = fitz.Rect(v_lines[col_idx], ty0, v_lines[col_idx + 1], ty1)
        for img_info in page.get_images():
            for img_rect in page.get_image_rects(img_info[0]):
                if col_rect.contains(img_rect):
                    try:
                        pix = fitz.Pixmap(doc, img_info[0])
                        if pix.width < MIN_IMAGE_SIZE or pix.height < MIN_IMAGE_SIZE:
                            continue
                        img_name = f"{issue_num}_{master_id}_p{page_num:04d}_{img_prefix}.png"
                        pix.save(os.path.join(IMAGE_DIR, img_name))
                        current_case["trademark_images"].append(img_name)
                    except Exception:
                        pass


def extract_page_content_with_font(page, table_bboxes):
    """표 밖 본문 블록만 뽑는다. 머리말·꼬리말(위아래 5%)과 표 안 글자는 뺀다."""
    page_height = page.rect.height
    blocks = []
    text_dict = page.get_text("dict")
    for block in text_dict["blocks"]:
        if "lines" not in block:
            continue
        b_text = ""
        for line in block["lines"]:
            for span in line["spans"]:
                clean_span = re.sub(r'[^\x00-\x7F가-힣\s\(\)\[\]\.,\d\-\/\?\!]+', '', span["text"])
                b_text += clean_span

        x0, y0, x1, y1 = block["bbox"]
        mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
        if y1 > page_height * 0.95 or y0 < page_height * 0.05:
            continue

        is_inside_table = any((tx0-5 <= mid_x <= tx1+5 and ty0-5 <= mid_y <= ty1+5) for tx0, ty0, tx1, ty1 in table_bboxes)
        if is_inside_table:
            continue

        blocks.append({"text": b_text.strip(), "bbox": block["bbox"]})
    return blocks


def process_single_pdf(file_info):
    """PDF 한 개를 쪽 순서대로 읽어 판례 목록을 만든다. 사건번호가 있는 표가 나오면 새 판례를 시작한다."""
    fname, start_page = file_info
    pdf_path = os.path.join(TARGET_DIR, fname)
    if not os.path.exists(pdf_path):
        return []

    print(f"🚀 {fname} 분석 시작")
    doc = fitz.open(pdf_path)
    results = []
    current_case = None
    is_collecting = False

    for i in range(start_page - 1, len(doc)):
        if MAX_CASES_PER_FILE and len(results) >= MAX_CASES_PER_FILE:
            break

        page = doc[i]
        page_num = i + 1
        tables = page.find_tables()
        table_bboxes = [t.bbox for t in tables.tables]

        all_elements = []
        for b in extract_page_content_with_font(page, table_bboxes):
            all_elements.append({"type": "text", "y": b["bbox"][1], "data": b["text"]})

        for t in tables.tables:
            all_elements.append({"type": "table", "y": t.bbox[1], "data": t})

        all_elements.sort(key=lambda x: x["y"])

        for element in all_elements:
            if element["type"] == "table":
                res = extract_table_data_adaptive(page, element["data"])
                if res["case_numbers"]:
                    if current_case:
                        results.append(current_case)
                        if MAX_CASES_PER_FILE and len(results) >= MAX_CASES_PER_FILE:
                            break

                    # 사건번호 이력(심판 → 특허법원 → 대법원)의 마지막 번호를 대표 사건번호로 쓴다
                    mid = res["case_numbers"][-1]
                    current_case = {
                        "master_case_id": mid,
                        "ruling_history": res["case_numbers"],
                        "registered_industry": res["registered_industry"],
                        "prior_use_industry": res["prior_use_industry"],
                        "source_file": fname,
                        "start_page": page_num,
                        "raw_text": "",
                        "trademark_images": []
                    }
                    is_collecting = False
                    save_trademark_images_vector(page, doc, element["data"], current_case, res["v_lines"], fname, page_num)
                    print(f"  📄 새 판례 감지: {mid} (p.{page_num})")

            elif element["type"] == "text" and current_case:
                text = element["data"]
                if not text:
                    continue

                # '1. 사건의 경위' 같은 첫 번호 머리가 나온 뒤부터 본문을 모은다
                if not is_collecting:
                    if re.search(r'^\d+\.\s*.*(경위|사실|배경|결정|위법|개요|기초)', text):
                        is_collecting = True

                if is_collecting:
                    current_case["raw_text"] += text + " "

    if current_case and current_case not in results:
        results.append(current_case)

    doc.close()
    return results


def main():
    setup_env()
    configs = list(TARGET_CONFIG.items())
    with Pool(processes=min(len(configs), cpu_count())) as pool:
        results_list = pool.map(process_single_pdf, configs)
    final_data = [item for sublist in results_list for item in sublist]
    with open(JSON_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_data, f, ensure_ascii=False, indent=2)
    print(f"✨ 완료! 총 {len(final_data)}개 추출됨.")


if __name__ == "__main__":
    main()
