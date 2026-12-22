import json, re, os, requests, time
import numpy as np
from typing import List, Dict
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

class CloudSemanticChunker:
    def __init__(self, min_size=300, max_size=1000, hard_limit=1300, threshold=0.6, window_size=2):
        self.endpoint = os.getenv("AZURE_EMBEDDING_ENDPOINT")
        self.api_key = os.getenv("AZURE_EMBEDDING_API_KEY")
        self.deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME")
        self.url = f"{self.endpoint}/openai/deployments/{self.deployment}/embeddings?api-version=2023-05-15"
        self.headers = {"Content-Type": "application/json", "api-key": self.api_key}
        self.min_size, self.max_size, self.hard_limit, self.threshold, self.window_size = min_size, max_size, hard_limit, threshold, window_size

    def _split_sentences(self, text: str) -> List[str]:
        text = re.sub(r'(\d{2,4})\.\s*(\d{1,2})\.\s*(\d{1,2})(\.?)', r'\1_D_\2_D_\3\4', text)
        text = re.sub(r'제\s*\d+\s*조(?:\s*제\s*\d+\s*항)?', lambda m: m.group().replace(" ", "_SP_"), text)
        text = re.sub(r'(\.)(?=[가-힣\d]\.)', r'\1\n', text)
        
        raw_sentences = re.split(r'(?<=\.)\s+', text)
        processed = []
        for s in raw_sentences:
            for sub_s in s.split('\n'):
                clean = sub_s.replace('_D_', '.').replace('_SP_', ' ').strip()
                if len(clean) > 1: processed.append(clean)
        return processed

    def _get_embeddings_batch(self, sents: List[str], batch_size: int = 20):
        all_embeddings = []
        for i in range(0, len(sents), batch_size):
            # API Rate Limit 보호를 위한 미세 지연 (전체 처리 시 필수)
            time.sleep(0.05) 
            try:
                res = requests.post(self.url, headers=self.headers, json={"input": sents[i:i+batch_size]}, timeout=60)
                res.raise_for_status()
                all_embeddings.extend([item['embedding'] for item in res.json()['data']])
            except: 
                print(f"⚠️ API 호출 실패. 2초 대기 후 재시도...")
                time.sleep(2)
                return None
        return np.array(all_embeddings) if all_embeddings else None

    def chunk(self, text: str) -> List[Dict]:
        sentences = self._split_sentences(text)
        embeddings = self._get_embeddings_batch(sentences)
        if embeddings is None: return self._fallback_chunking(sentences)
        
        similarities = []
        for i in range(len(embeddings) - self.window_size):
            win_a = embeddings[i : i + self.window_size].mean(axis=0)
            win_b = embeddings[i + 1 : i + 1 + self.window_size].mean(axis=0)
            sim = np.dot(win_a, win_b) / (np.linalg.norm(win_a) * np.linalg.norm(win_b))
            similarities.append(sim)
        
        chunks, curr_sents, curr_len = [], [], 0
        for i, sent in enumerate(sentences):
            is_major_marker = bool(re.match(r'^(\d+\.|[가-힣]\.)', sent))
            
            if curr_sents:
                sim = similarities[i-1] if i > 0 and i-1 < len(similarities) else 1.0
                is_date_fragment = bool(re.match(r'^\d{1,2}\.', sent))
                
                over_limit = (curr_len + len(sent) > self.max_size)
                semantic_break = (sim < self.threshold and curr_len >= self.min_size)
                
                if (is_major_marker or over_limit or semantic_break) and not is_date_fragment:
                    txt = " ".join(curr_sents).strip()
                    chunks.append({"text": txt, "char_count": len(txt)})
                    curr_sents, curr_len = [], 0

            curr_sents.append(sent)
            curr_len += len(sent)
            
            if curr_len >= self.hard_limit:
                txt = " ".join(curr_sents).strip()
                chunks.append({"text": txt, "char_count": len(txt)})
                curr_sents, curr_len = [], 0
        
        if curr_sents:
            txt = " ".join(curr_sents).strip()
            chunks.append({"text": txt, "char_count": len(txt)})
        return self._merge_logic(chunks)

    def _merge_logic(self, chunks: List[Dict]) -> List[Dict]:
        if len(chunks) < 2: return chunks
        res = []
        for c in chunks:
            is_major_marker = bool(re.match(r'^(\d+\.|[가-힣]\.)', c['text']))
            is_conclusion = any(k in c['text'][:45] for k in ['소결', '결론', '주문', '기각한다', '이유 없다'])
            if res and (is_conclusion or (not is_major_marker and c['char_count'] < 180)):
                prev = res.pop()
                merged = prev['text'] + " " + c['text']
                res.append({"text": merged, "char_count": len(merged)})
            else:
                res.append(c)
        return res

    def _fallback_chunking(self, sentences):
        chunks, curr, c_len = [], [], 0
        for s in sentences:
            if curr and c_len + len(s) > self.max_size:
                chunks.append({"text": " ".join(curr).strip(), "char_count": c_len})
                curr, c_len = [], 0
            curr.append(s); c_len += len(s)
        if curr: chunks.append({"text": " ".join(curr), "char_count": c_len})
        return chunks

class LegalMetadataExtractor:
    def __init__(self):
        self.categories = {
            'C': ['관념', '개념', '뜻', '성질', '용도', '품질', '직감'],
            'P': ['호칭', '발음', '칭호', '소리', '음절', '음역', '단어', '명사', '동사', '문구', '글자'],
            'V': ['외관', '형상', '도안', '디자인', '모양', '색채', '서체', '관찰']
        }
        self.neg_pattern = r'(않다|어렵다|부족하다|부정된다|다르다|상이|차이|무관|결여|없다|배척)'

    def _get_hml(self, text: str) -> str:
        hits = {'C': 0, 'V': 0, 'P': 0}
        for cat in ['C', 'V', 'P']:
            for kw in self.categories[cat]:
                for m in re.finditer(re.escape(kw), text):
                    if not re.search(self.neg_pattern, text[m.start() : m.start() + 90]):
                        hits[cat] += 1
        if hits['C'] > 0 and hits['P'] == 0:
            if any(k in text for k in ['상표', '표장', '문자', '기호']): hits['P'] = 1
        return "".join(['H' if hits[k] >= 3 else ('M' if hits[k] >= 1 else 'L') for k in ['C', 'V', 'P']])

    def extract_metadata(self, text: str) -> Dict:
        header = text[:200]
        is_legal = re.search(r'(관련\s*법리|판단\s*기준|상표법\s*제\d+조|\(대법원.*\))', header)
        return {"topic": '법리' if is_legal else '본문', "pattern": self._get_hml(text)}

# [Production 전용] 대용량 처리 함수
def run_step2_full_production(input_file='step1_cleansing.json', output_file='step2_semantic_chunking_final.json'):
    if not os.path.exists(input_file):
        print(f"❌ 입력 파일 {input_file}이 존재하지 않습니다.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"🚀 전체 {len(data)}건의 판례 처리를 시작합니다.")
    chunker, extractor = CloudSemanticChunker(), LegalMetadataExtractor()
    all_chunks = []

    # tqdm을 사용하여 전체 진행률 표시
    for case in tqdm(data, desc="Batch Processing"):
        orig_meta = case.get('metadata', {})
        case_id = case.get('case_id', 'unknown')
        
        try:
            chunks = chunker.chunk(case['cleansed_text'])
            for i, c in enumerate(chunks):
                meta = extractor.extract_metadata(c['text'])
                clean_metadata = {
                    "case_id": case_id,
                    "file_name": orig_meta.get('source_file', 'unknown.pdf'),
                    "start_page": str(orig_meta.get('start_page', '1')),
                    "chunk_index": i,
                    "similarity_pattern": meta['pattern'],
                    "topic": meta['topic']
                }
                if 'ruling_history' in orig_meta: 
                    clean_metadata['ruling_history'] = orig_meta['ruling_history']
                
                all_chunks.append({"chunk_id": f"{case_id}_C{i+1}", "text": c['text'], "metadata": clean_metadata})
        except Exception as e:
            print(f"❌ 에러 발생 (Case ID: {case_id}): {e}")
            continue

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    
    print(f"✨ 전체 처리 완료! 총 {len(all_chunks)}개의 청크가 {output_file}에 저장되었습니다.")

if __name__ == "__main__":
    run_step2_full_production()