import os
import json
import re
import random
import PyPDF2
from flask import current_app
from app.models import db, Book, Summary
from app.services.transformer_summarizer import get_transformer_service
from app.services.evaluation import compute_rouge_scores, log_rouge_scores


def _set_progress(book, status, progress, error=None):
    book.processing_status = status
    book.processing_progress = int(progress)
    if error:
        book.processing_error = str(error)
    db.session.commit()

def extract_text(file_path):
    """Extracts text from a given file (PDF or TXT) using Document Intelligence Layer when applicable."""
    _, ext = os.path.splitext(file_path)
    text = ""
    try:
        # Check if file exists
        if not os.path.exists(file_path):
             print(f"File not found: {file_path}")
             return None

        if ext.lower() == '.pdf':
            # Integrate PaddleOCR + PP-StructureV3 Document Intelligence Layer
            try:
                from app.services.document_processing import process_pdf_document
                config_obj = getattr(current_app, 'config', None)
                result = process_pdf_document(file_path, config_obj=config_obj)
                if result and result.get("markdown"):
                    return result["markdown"].strip()
            except Exception as doc_exc:
                print(f"Document Intelligence Layer fallback to PyPDF2: {doc_exc}")

            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    # Some PDF pages return None when text is image-only or unreadable.
                    page_text = page.extract_text() or ""
                    text += page_text + "\n"
        elif ext.lower() == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
    except Exception as e:
        print(f"Error extracting text: {e}")
        return None
    return text.strip()


def _is_boilerplate_line(line):
    """Returns True when a line looks like disclaimer/boilerplate text."""
    boilerplate_patterns = [
        r"confidential",
        r"intended solely",
        r"educational institutions",
        r"received this document through email in error",
        r"notify the system manager",
        r"proprietary information",
        r"disseminate",
        r"distribute",
        r"copy through e-?mail",
        r"disclaimer"
    ]
    lowered = line.lower()
    return any(re.search(pattern, lowered) for pattern in boilerplate_patterns)


def _clean_extracted_text(text):
    """Normalize spacing and remove obvious boilerplate lines."""
    if not text:
        return ""

    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    lines = [ln for ln in lines if not _is_boilerplate_line(ln)]

    # Remove repeating lines that often come from headers/footers in PDFs.
    seen = set()
    unique_lines = []
    for ln in lines:
        key = ln.lower()
        if key in seen:
            continue
        seen.add(key)
        unique_lines.append(ln)

    cleaned = "\n".join(unique_lines)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def _sentence_chunks(cleaned_text):
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', cleaned_text) if s.strip()]
    return [s for s in sentences if len(s) >= 28]


def _select_distributed_sentences(chunks, target_words):
    """Pick sentences from across the whole document for end-to-end coverage."""
    if not chunks:
        return []

    picked = []
    used_idx = set()
    total_words = 0
    step = max(1, len(chunks) // 12)
    idx = 0

    while idx < len(chunks) and total_words < target_words:
        if idx not in used_idx:
            sentence = chunks[idx]
            picked.append(sentence)
            used_idx.add(idx)
            total_words += len(sentence.split())
        idx += step

    # Fill remaining capacity with longest informative sentences.
    if total_words < target_words:
        ranked = sorted(
            [(i, s) for i, s in enumerate(chunks) if i not in used_idx],
            key=lambda x: len(x[1]),
            reverse=True
        )
        for i, sentence in ranked:
            picked.append(sentence)
            used_idx.add(i)
            total_words += len(sentence.split())
            if total_words >= target_words:
                break

    return picked


def _extractive_summary(cleaned_text, target_words):
    chunks = _sentence_chunks(cleaned_text)
    if not chunks:
        fallback = cleaned_text[:900]
        return fallback + "..." if len(cleaned_text) > 900 else fallback

    picked = _select_distributed_sentences(chunks, target_words)
    return " ".join(picked)


def _bullet_summary(cleaned_text, bullet_count=8):
    chunks = _sentence_chunks(cleaned_text)
    if not chunks:
        return "- No readable content available."

    concepts = {c.lower() for c in _extract_concepts(cleaned_text, concept_limit=20)}
    concept_list = _extract_concepts(cleaned_text, concept_limit=20)

    # Build smaller candidate fragments so bullets stay short and readable.
    fragments = []
    for sentence in chunks:
        parts = re.split(r",|;|:|\s+-\s+|\band\b|\bwith\b", sentence, flags=re.IGNORECASE)
        for part in parts:
            text = re.sub(r"\s+", " ", part).strip(" .,-")
            word_count = len(text.split())
            if 6 <= word_count <= 24:
                fragments.append(text)

    if not fragments:
        fragments = chunks[:]

    def score(sentence):
        words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", sentence.lower())
        concept_hits = sum(1 for w in words if w in concepts)
        # Prefer compact fragments around 10-14 words.
        ideal_len = 12
        len_penalty = abs(len(words) - ideal_len) / 12
        return concept_hits - len_penalty

    ranked = sorted(fragments, key=score, reverse=True)

    def tighten_sentence(sentence, max_words=14):
        head = sentence.strip()
        words = head.split()
        if len(words) > max_words:
            head = " ".join(words[:max_words]).rstrip(',.') + "..."
        return head

    def pick_highlight_prefix(sentence):
        lower = sentence.lower()
        for concept in concept_list:
            if concept.lower() in lower:
                return concept
        return None

    compact = []
    seen = set()
    for sentence in ranked:
        short = tighten_sentence(sentence)
        key = short.lower()
        if not short or key in seen:
            continue
        seen.add(key)

        prefix = pick_highlight_prefix(short)
        if prefix:
            compact.append(f"{prefix}: {short}")
        else:
            compact.append(short)

        if len(compact) >= bullet_count:
            break

    return "\n".join([f"- {item}" for item in compact])


def _extract_concepts(cleaned_text, concept_limit=10):
    stop_words = {
        'the', 'and', 'for', 'that', 'with', 'this', 'from', 'have', 'are', 'was', 'were',
        'into', 'about', 'their', 'your', 'will', 'only', 'through', 'than', 'been', 'while',
        'where', 'when', 'which', 'also', 'using', 'used', 'they', 'them', 'there', 'within'
    }
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", cleaned_text.lower())
    freq = {}
    for word in words:
        if word in stop_words:
            continue
        freq[word] = freq.get(word, 0) + 1

    ranked = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    concepts = [name.title() for name, _ in ranked[:concept_limit]]
    return concepts


def _build_mindmap(concepts):
    return {
        'root': 'Document Concepts',
        'children': [{'name': c} for c in concepts]
    }


def _build_structured_mindmap(cleaned_text, concepts):
    """Build a hierarchical mindmap from concepts + related sentence snippets."""
    sentences = _sentence_chunks(cleaned_text)
    tree = {
        'root': 'Document Concepts',
        'children': []
    }

    if not concepts:
        return tree

    for concept in concepts[:8]:
        concept_l = concept.lower()
        related = []
        for sentence in sentences:
            if concept_l in sentence.lower():
                # Keep short node labels for readable graph rendering.
                snippet = sentence.strip()
                if len(snippet) > 62:
                    snippet = snippet[:59].rstrip() + '...'
                related.append(snippet)

        # Deduplicate while preserving order.
        seen = set()
        unique_related = []
        for item in related:
            key = item.lower()
            if key in seen:
                continue
            seen.add(key)
            unique_related.append(item)

        child = {
            'name': concept,
            'children': [{'name': r} for r in unique_related[:2]]
        }
        tree['children'].append(child)

    return tree


def build_quiz_questions(source_text, num_questions=5):
    """Generate simple MCQ-style quiz questions from a summary or document text.

    Each question blanks out a key content word in a sentence and offers
    multiple choices drawn from other important words in the text.
    """
    if not source_text:
        return []

    cleaned = _clean_extracted_text(source_text)
    if not cleaned:
        return []

    # Sentence segmentation
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', cleaned) if s.strip()]
    sentences = [s for s in sentences if len(s.split()) >= 8]
    if not sentences:
        return []

    stop_words = {
        'the', 'and', 'for', 'that', 'with', 'this', 'from', 'have', 'are', 'was', 'were',
        'into', 'about', 'their', 'your', 'will', 'only', 'through', 'than', 'been', 'while',
        'where', 'when', 'which', 'also', 'using', 'used', 'they', 'them', 'there', 'within',
        'such', 'these', 'those', 'very', 'more', 'most', 'many', 'some', 'any', 'each'
    }

    # Collect candidate content words for distractors.
    all_words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", cleaned)
    vocab = [w for w in {w.lower() for w in all_words} if w not in stop_words]
    if not vocab:
        return []

    questions = []

    random.shuffle(sentences)
    for sentence in sentences:
        # Find candidate keyword in this sentence.
        tokens = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", sentence)
        candidates = [t for t in tokens if t.lower() not in stop_words]
        if not candidates:
            continue

        keyword = random.choice(candidates)
        pattern = re.compile(re.escape(keyword), re.IGNORECASE)
        question_text = pattern.sub("____", sentence, count=1)

        correct = keyword
        # Build distractors from global vocab excluding the correct word.
        distract_pool = [w for w in vocab if w.lower() != correct.lower()]
        random.shuffle(distract_pool)
        distractors = distract_pool[:3]
        while len(distractors) < 3:
            distractors.append("option")

        options = [correct] + distractors
        random.shuffle(options)
        correct_index = options.index(correct)

        questions.append({
            'prompt': question_text,
            'options': options,
            'correct_index': correct_index,
        })

        if len(questions) >= num_questions:
            break

    return questions


def generate_summaries(text, selected_types):
    if not text:
        return {}

    cleaned = _clean_extracted_text(text)
    if not cleaned:
        return {
            'short': 'Could not find readable text content. This PDF may be scanned/image-based and may require OCR.'
        }

    # Always run the full pipeline for end-to-end analysis.
    requested = {'short', 'medium', 'detailed', 'bullets', 'mindmap'}
    payload = {}

    # Prefer real transformer summarization (GPT API or local BART/T5), then fallback.
    transformer_result = None
    try:
        transformer_result = get_transformer_service().summarize_document(cleaned)
    except Exception:
        transformer_result = None

    if 'short' in requested:
        payload['short'] = (
            (transformer_result or {}).get('short')
            or _extractive_summary(cleaned, target_words=90)
        )
    if 'medium' in requested:
        payload['medium'] = (
            (transformer_result or {}).get('medium')
            or _extractive_summary(cleaned, target_words=150)
        )
    if 'detailed' in requested:
        payload['detailed'] = (
            (transformer_result or {}).get('detailed')
            or _extractive_summary(cleaned, target_words=220)
        )
    if 'bullets' in requested:
        payload['bullets'] = _bullet_summary(cleaned)

    if 'mindmap' in requested or 'bullets' in requested or 'medium' in requested or 'detailed' in requested:
        concepts = _extract_concepts(cleaned, concept_limit=10)
        payload['mindmap'] = json.dumps(_build_structured_mindmap(cleaned, concepts), ensure_ascii=True)

    return payload


def process_book(book_id, selected_types=None):
    """
    Extracts text and generates a summary for a given book.
    Updates the Book and creates a Summary record.
    """
    book = Book.query.get(book_id)
    if not book:
        return False

    try:
        _set_progress(book, 'extracting', 10)
    except Exception:
        pass

    upload_folder = current_app.config['UPLOAD_FOLDER']
    full_path = os.path.join(upload_folder, book.file_path)

    # 1. Extract Text
    extracted_text = extract_text(full_path)
    if not extracted_text:
        try:
            _set_progress(book, 'failed', 100, 'No readable text found during extraction.')
        except Exception:
            pass
        return False
    
    book.extracted_text = extracted_text
    try:
        _set_progress(book, 'preprocessing', 35)
    except Exception:
        pass
    
    # 2. Generate multiple summaries + mindmap concepts
    generated = generate_summaries(extracted_text, selected_types)
    if not generated:
        try:
            _set_progress(book, 'failed', 100, 'Summary generation returned empty output.')
        except Exception:
            pass
        return False

    try:
        _set_progress(book, 'summarizing', 72)
    except Exception:
        pass

    # 3. Create or update each summary type record
    existing = {((row.parameters or '').lower()): row for row in book.summaries}
    for summary_type, summary_content in generated.items():
        if summary_type in existing:
            row = existing[summary_type]
            row.summary_text = summary_content
            row.model_used = 'Transformer + Heuristic Pipeline'
        else:
            row = Summary(
                book_id=book.id,
                summary_text=summary_content,
                model_used='Transformer + Heuristic Pipeline',
                parameters=summary_type
            )
            db.session.add(row)

    # 3b. Evaluate generated summaries (proxy evaluation against source text) and log scores.
    rouge_scores = {}
    if generated.get('short'):
        rouge_scores['short'] = compute_rouge_scores(extracted_text, generated['short'])
    if generated.get('medium'):
        rouge_scores['medium'] = compute_rouge_scores(extracted_text, generated['medium'])
    if generated.get('detailed'):
        rouge_scores['detailed'] = compute_rouge_scores(extracted_text, generated['detailed'])
    if rouge_scores:
        try:
            log_rouge_scores(book.id, rouge_scores)
        except Exception:
            pass
    
    # 4. Mark as processed
    book.processed = True
    book.processing_error = None
    book.processing_status = 'completed'
    book.processing_progress = 100
    db.session.commit()
    
    return True
