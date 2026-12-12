"""Parses the Word math question banks in `docs/` into `data/demo_class/question_bank_seed.json`."""

from __future__ import annotations

import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
LETTER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}


def _read_docx_blocks(path: Path) -> Tuple[List[str], List[List[List[str]]]]:
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    body = root.find("w:body", NS)
    paragraphs: List[str] = []
    tables: List[List[List[str]]] = []
    for el in body:
        tag = el.tag.split("}")[-1]
        if tag == "p":
            txt = "".join(t.text or "" for t in el.findall(".//w:t", NS)).strip()
            if txt:
                paragraphs.append(txt)
        elif tag == "tbl":
            rows: List[List[str]] = []
            for tr in el.findall("w:tr", NS):
                cells = [
                    " ".join(
                        "".join(t.text or "" for t in p.findall(".//w:t", NS)).strip()
                        for p in tc.findall(".//w:p", NS)
                    ).strip()
                    for tc in tr.findall("w:tc", NS)
                ]
                rows.append(cells)
            tables.append(rows)
    return paragraphs, tables


def _map_daiso7_topic_skills(lesson_num: int, q_num: int, prompt: str) -> Tuple[str, List[str]]:
    if lesson_num == 1:
        return "Số học", ["Số nguyên", "Addition and Subtraction Integers"]
    if lesson_num == 2:
        if "|" in prompt or "giá trị tuyệt đối" in prompt.lower():
            return "Số học", ["Giá trị tuyệt đối", "Absolute Value", "Multiplication and Division Integers"]
        return "Số học", ["Số nguyên", "Multiplication and Division Integers"]
    if lesson_num == 3:
        if "bcnn" in prompt.lower() or q_num in (5, 6, 8, 9):
            return "Số học", ["Bội chung nhỏ nhất", "LCM", "DIVIDING-MULTIPLE-WHOLES"]
        return "Số học", ["Ước chung lớn nhất", "GCF", "DIVIDING-MULTIPLE-WHOLES"]
    if lesson_num == 4:
        if q_num in (1, 2, 6):
            return "Phân số & Tỉ lệ", ["Phân số", "EQUIVALENT-FRACTIONS"]
        if q_num in (3, 5, 7):
            return "Phân số & Tỉ lệ", ["Phân số", "MIXED-IMPROPER-FRACTIONS"]
        return "Phân số & Tỉ lệ", ["Phân số", "Ordering Fractions"]
    if lesson_num == 5:
        return "Phân số & Tỉ lệ", ["Phân số", "Addition and Subtraction Fractions"]
    if lesson_num == 6:
        return "Phân số & Tỉ lệ", ["Quy đổi phân số", "Conversion of Fraction Decimals Percents"]
    if lesson_num == 7:
        if q_num in (4, 5, 7):
            return "Phân số & Tỉ lệ", ["Tỷ lệ phần trăm", "Finding Percents", "Percent Of"]
        return "Phân số & Tỉ lệ", ["Tỷ lệ phần trăm", "Percent Of", "Calculations with Percents"]
    if lesson_num == 8:
        return "Phân số & Tỉ lệ", ["Tỉ lệ thức", "Proportion"]
    if lesson_num == 9:
        return "Đại số", ["Biểu thức đại số", "Write expression"]
    if lesson_num == 10:
        if q_num in (1, 2, 6, 7):
            return "Đại số", ["Thu gọn biểu thức đại số", "Combining Like Terms"]
        return "Đại số", ["Thu gọn biểu thức đại số", "Distributive Property", "Combining Like Terms"]
    if lesson_num == 11:
        return "Đại số", ["Phương trình bậc nhất", "Equation Solving Two or Fewer Steps"]
    if lesson_num == 12:
        return "Đại số", ["Phương trình nhiều bước", "Equation Solving More Than Two Steps"]
    if lesson_num == 13:
        return "Đại số", ["Quy luật dãy số", "PATTERNS-ONE-STEP", "PATTERN-MATCHING-SOLVING"]
    if lesson_num == 14:
        return "Hình học", ["Góc hình học", "Angles", "ANGLES-ANGLEPAIRS"]
    if lesson_num == 15:
        if q_num in (1, 4, 6):
            return "Hình học", ["Diện tích hình học", "Area Triangle"]
        if q_num in (5, 7):
            return "Hình học", ["Diện tích hình học", "Area Trapezoid"]
        return "Hình học", ["Diện tích hình học", "Area Rectangle"]
    if lesson_num == 16:
        if q_num in (5, 7, 8):
            return "Hình học", ["Thể tích", "Volume Cylinder"]
        return "Hình học", ["Thể tích", "Volume Rectangular Prism"]
    if lesson_num == 17:
        return "Hàm số", ["Đồ thị tọa độ", "FIRST-QUAD-GRAPHING"]
    if lesson_num == 18:
        if q_num in (3, 5, 10):
            return "Hàm số", ["Hàm số bậc nhất", "Finding X/Y Intercepts", "Slope Intercept"]
        return "Hàm số", ["Hàm số bậc nhất", "Slope Intercept and Linear Functions"]
    if lesson_num == 19:
        if q_num >= 8:
            return "Xác suất", ["Xác suất", "Probability of Two Distinct Events"]
        return "Xác suất", ["Xác suất", "Probability of a Single Event"]
    if lesson_num == 20:
        return "Xác suất", ["Thống kê", "Statistics"]
    return "Xác suất", ["Biểu đồ Venn", "Tập hợp", "Venn Diagram", "Sets"]


def parse_daiso7(path: Path) -> List[Dict[str, Any]]:
    paragraphs, _ = _read_docx_blocks(path)
    lesson_answers: Dict[int, Dict[int, str]] = {}
    in_answers = False
    for line in paragraphs:
        if line == "Đáp án":
            in_answers = True
            continue
        if in_answers:
            m = re.match(r"^Bài\s+(\d+):\s*(.+)$", line)
            if m:
                lnum = int(m.group(1))
                pairs = re.findall(r"(\d+)([A-D])", m.group(2))
                lesson_answers[lnum] = {int(q): ans for q, ans in pairs}

    questions: List[Dict[str, Any]] = []
    cur_lesson_num = 0
    cur_lesson_title = ""
    cur_q_num = 0
    cur_level = ""
    cur_prompt = ""
    cur_options: List[str] = []

    def flush_question():
        nonlocal cur_q_num, cur_level, cur_prompt, cur_options
        if cur_lesson_num and cur_q_num and cur_prompt and len(cur_options) == 4:
            ans_letter = lesson_answers[cur_lesson_num][cur_q_num]
            correct_idx = LETTER_TO_IDX[ans_letter]
            topic, skills = _map_daiso7_topic_skills(cur_lesson_num, cur_q_num, cur_prompt)
            ans_text = cur_options[correct_idx]
            questions.append({
                "id": f"ds7-b{cur_lesson_num:02d}-q{cur_q_num:02d}",
                "source": "ngan_hang_dai_so_7",
                "level": cur_level,
                "lesson": cur_lesson_title,
                "topic": topic,
                "skills": skills,
                "prompt": f"[{cur_level}] {cur_prompt}",
                "options": list(cur_options),
                "correct_index": correct_idx,
                "explanation": f"Đáp án đúng là {ans_letter}. {ans_text} (Chủ đề: {cur_lesson_title}).",
                "hints": [
                    f"Bước 1: Xác định dạng bài thuộc {cur_lesson_title} ({skills[0]}).",
                    "Bước 2: Thực hiện phép tính/biến đổi cẩn thận theo quy tắc và đối chiếu 4 lựa chọn.",
                ],
                "image_url": None,
            })
        cur_q_num = 0
        cur_level = ""
        cur_prompt = ""
        cur_options = []

    for line in paragraphs:
        if line == "Đáp án":
            flush_question()
            break
        m_lesson = re.match(r"^Bài\s+(\d+)\.\s*(.+)$", line)
        if m_lesson:
            flush_question()
            cur_lesson_num = int(m_lesson.group(1))
            cur_lesson_title = m_lesson.group(2).strip()
            continue
        m_q = re.match(r"^Câu\s+(\d+)\s*\(([^)]+)\)\.\s*(.+)$", line)
        if m_q:
            flush_question()
            cur_q_num = int(m_q.group(1))
            cur_level = m_q.group(2).strip()
            cur_prompt = m_q.group(3).strip()
            continue
        m_opt = re.match(r"^([A-D])\.\s*(.+)$", line)
        if m_opt and cur_q_num:
            cur_options.append(m_opt.group(2).strip())

    return questions


TONGHOP_VI_SKILL_PREFIX: Dict[str, Tuple[str, List[str]]] = {
    "Equation Solving Two or Fewer Steps": ("Đại số", ["Phương trình bậc nhất"]),
    "Equation Solving More Than Two Steps": ("Đại số", ["Phương trình nhiều bước"]),
    "Write expression": ("Đại số", ["Biểu thức đại số"]),
    "Distributive Property": ("Đại số", ["Thu gọn biểu thức đại số"]),
    "Combining Like Terms": ("Đại số", ["Thu gọn biểu thức đại số"]),
    "PATTERNS-ONE-STEP": ("Đại số", ["Quy luật dãy số"]),
    "PATTERN-MATCHING-SOLVING": ("Đại số", ["Quy luật dãy số"]),
    "Addition and Subtraction Integers": ("Số học", ["Số nguyên"]),
    "Multiplication and Division Integers": ("Số học", ["Số nguyên"]),
    "Absolute Value": ("Số học", ["Giá trị tuyệt đối"]),
    "Subtraction Whole Numbers": ("Số học", ["Phép trừ số tự nhiên"]),
    "GCF": ("Số học", ["Ước chung lớn nhất"]),
    "LCM": ("Số học", ["Bội chung nhỏ nhất"]),
    "DIVIDING-MULTIPLE-WHOLES": ("Số học", ["Phép chia số nguyên"]),
    "Percent Of": ("Phân số & Tỉ lệ", ["Tỷ lệ phần trăm"]),
    "Finding Percents": ("Phân số & Tỉ lệ", ["Tỷ lệ phần trăm"]),
    "Conversion of Fraction Decimals Percents": ("Phân số & Tỉ lệ", ["Quy đổi phân số"]),
    "Proportion": ("Phân số & Tỉ lệ", ["Tỉ lệ thức"]),
    "Addition and Subtraction Fractions": ("Phân số & Tỉ lệ", ["Phân số"]),
    "Ordering Fractions": ("Phân số & Tỉ lệ", ["Phân số"]),
    "EQUIVALENT-FRACTIONS": ("Phân số & Tỉ lệ", ["Phân số"]),
    "MIXED-IMPROPER-FRACTIONS": ("Phân số & Tỉ lệ", ["Phân số"]),
    "Area Rectangle": ("Hình học", ["Diện tích hình học"]),
    "Area Triangle": ("Hình học", ["Diện tích hình học"]),
    "Area Trapezoid": ("Hình học", ["Diện tích hình học"]),
    "Volume Rectangular Prism": ("Hình học", ["Thể tích"]),
    "Volume Cylinder": ("Hình học", ["Thể tích"]),
    "ANGLES-ANGLEPAIRS": ("Hình học", ["Góc hình học", "Angles"]),
    "FIRST-QUAD-GRAPHING": ("Hàm số", ["Đồ thị tọa độ"]),
    "Finding X/Y Intercepts": ("Hàm số", ["Hàm số bậc nhất"]),
    "Slope Intercept": ("Hàm số", ["Hàm số bậc nhất", "Slope Intercept and Linear Functions"]),
    "Probability": ("Xác suất", ["Xác suất", "Probability of a Single Event"]),
    "Statistics": ("Xác suất", ["Thống kê"]),
    "Sets": ("Xác suất", ["Biểu đồ Venn", "Tập hợp", "Venn Diagram"]),
}


def parse_tonghop(path: Path) -> List[Dict[str, Any]]:
    paragraphs, tables = _read_docx_blocks(path)
    answer_meta: Dict[int, Dict[str, str]] = {}
    if tables:
        for row in tables[0][1:]:
            if len(row) >= 4 and row[0].strip().isdigit():
                q_num = int(row[0].strip())
                answer_meta[q_num] = {
                    "answer": row[1].strip().upper(),
                    "skill": row[2].strip(),
                    "explanation": row[3].strip(),
                }

    questions: List[Dict[str, Any]] = []
    cur_section = ""
    cur_q_num = 0
    cur_prompt = ""
    cur_options: List[str] = []

    def _split_inline_options(line: str) -> List[str]:
        parts = re.split(r"(?:^|\t+|\s{2,})(?=[A-D]\.\s)", line.strip())
        opts: List[str] = []
        for part in parts:
            m = re.match(r"^[A-D]\.\s*(.+)$", part.strip())
            if m:
                opts.append(m.group(1).strip())
        return opts

    def flush_question():
        nonlocal cur_q_num, cur_prompt, cur_options
        if cur_q_num and cur_prompt and len(cur_options) == 4:
            meta = answer_meta[cur_q_num]
            ans_letter = meta["answer"]
            skill_raw = meta["skill"]
            topic, vi_skills = TONGHOP_VI_SKILL_PREFIX[skill_raw]
            skills = list(dict.fromkeys([*vi_skills, skill_raw]))
            image_url = "/media/hinh1.png" if cur_q_num in (57, 58) else None
            questions.append({
                "id": f"tonghop-q{cur_q_num:02d}",
                "source": "de_luyen_tap_tong_hop",
                "level": "Tổng hợp",
                "lesson": cur_section,
                "topic": topic,
                "skills": skills,
                "prompt": cur_prompt,
                "options": list(cur_options),
                "correct_index": LETTER_TO_IDX[ans_letter],
                "explanation": meta["explanation"],
                "hints": [
                    f"Bước 1: Áp dụng kỹ năng {vi_skills[0]} ({skill_raw}).",
                    f"Bước 2: Gợi ý trọng tâm — {meta['explanation']}",
                ],
                "image_url": image_url,
            })
        cur_q_num = 0
        cur_prompt = ""
        cur_options = []

    for line in paragraphs:
        if line == "ĐÁP ÁN VÀ HƯỚNG DẪN GIẢI":
            flush_question()
            break
        if re.match(r"^Phần\s+[IVX]+\.", line):
            flush_question()
            cur_section = line.strip()
            continue
        m_q = re.match(r"^Câu\s+(\d+)\.\s*(.+)$", line)
        if m_q:
            flush_question()
            cur_q_num = int(m_q.group(1))
            cur_prompt = m_q.group(2).strip()
            continue
        if cur_q_num and re.match(r"^[A-D]\.\s+", line):
            cur_options.extend(_split_inline_options(line))

    return questions


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    daiso_path = repo_root / "docs" / "ngan-hang-cau-hoi-dai-so-7.docx"
    tonghop_path = repo_root / "docs" / "De_luyen_tap_Toan_tong_hop.docx"

    ds7 = parse_daiso7(daiso_path)
    th = parse_tonghop(tonghop_path)
    all_questions = ds7 + th

    assert len(ds7) == 210, f"Expected 210 questions in dai so 7, got {len(ds7)}"
    assert len(th) == 68, f"Expected 68 questions in tong hop, got {len(th)}"
    for item in all_questions:
        assert len(item["options"]) == 4, f"Invalid options in {item['id']}"
        assert 0 <= item["correct_index"] <= 3, f"Invalid answer in {item['id']}"

    out_path = repo_root / "data" / "demo_class" / "question_bank_seed.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_questions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(all_questions)} questions ({len(ds7)} dai-so-7 + {len(th)} tong-hop) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
