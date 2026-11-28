import json
import pickle
import re
import unicodedata
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pyvi import ViTokenizer
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

app = FastAPI(title="API Chatbot Tư vấn Tuyển sinh Đại học")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://127.0.0.1"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# app.py nằm trong backend/, thư mục artifacts nằm ngang hàng với backend/
PROJECT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_DIR / "chatbot_vixstory_artifacts"

TOPIC_LABELS_VI = {
    "hoc_phi_hoc_bong": "Học phí & Học bổng",
    "tuyen_sinh_xet_tuyen": "Tuyển sinh & Xét tuyển",
    "nghe_nghiep_viec_lam": "Nghề nghiệp & Việc làm",
    "quy_che_quy_dinh": "Quy chế & Quy định",
    "chuong_trinh_dao_tao": "Chương trình đào tạo",
}

print(f"Đang khởi động hệ thống trên thiết bị: {DEVICE}")
print(f"Đường dẫn dữ liệu: {ARTIFACTS_DIR}")

if not ARTIFACTS_DIR.exists():
    raise FileNotFoundError(
        f"Không tìm thấy thư mục dữ liệu: {ARTIFACTS_DIR}. "
        "Hãy đặt chatbot_vixstory_artifacts ngang hàng với thư mục backend."
    )

with open(ARTIFACTS_DIR / "model_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

with open(ARTIFACTS_DIR / "corpus_documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

for doc in documents:
    doc["school_name"] = str(doc.get("school_name", "")).strip()
    doc["school_name_lower"] = doc["school_name"].lower()

ALL_SCHOOL_NAMES = sorted(
    {d["school_name"] for d in documents if d["school_name"]},
    key=len,
    reverse=True,
)

# Chuẩn hóa tiếng Việt để so khớp tên trường và từ khóa.
def normalize_text(value: str) -> str:
    value = str(value or "").lower().replace("đ", "d")
    value = unicodedata.normalize("NFD", value)
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def build_school_aliases():
    aliases = {}
    for school in ALL_SCHOOL_NAMES:
        full = normalize_text(school)
        candidates = {full}

        # Tạo tên rút gọn từ tên trường trong corpus.
        short = re.sub(r"^(truong )?(dai hoc|dh)\s+", "", full)
        short = re.sub(r",?\s*(dai hoc quoc gia|dhqg).*$", "", short).strip()
        if short:
            candidates.add(short)

        # Chỉ nhận tên rút gọn khi người dùng nhập riêng tên đó,
        # hoặc có dấu hiệu rõ ràng đang nhắc đến một trường.
        for alias in candidates:
            if alias:
                aliases.setdefault(alias, set()).add(school)
    return aliases


SCHOOL_ALIASES = build_school_aliases()
corpus_embeddings = np.load(ARTIFACTS_DIR / "corpus_embeddings.npy")

with open(ARTIFACTS_DIR / "bm25.pkl", "rb") as f:
    bm25 = pickle.load(f)

with open(ARTIFACTS_DIR / "label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

classifier_tokenizer = AutoTokenizer.from_pretrained(str(ARTIFACTS_DIR / "classifier"))
classifier_model = AutoModelForSequenceClassification.from_pretrained(
    str(ARTIFACTS_DIR / "classifier")
).to(DEVICE)
classifier_model.eval()

embedding_model = SentenceTransformer(str(ARTIFACTS_DIR / "retriever"), device=DEVICE)

generation_tokenizer = AutoTokenizer.from_pretrained(config["generation_model"])
generation_model = AutoModelForCausalLM.from_pretrained(
    config["generation_model"],
    torch_dtype=torch.float16 if DEVICE != "cpu" else torch.float32,
).to(DEVICE)
generation_model.eval()

print(f"Đã nạp {len(documents)} tài liệu thuộc {len(ALL_SCHOOL_NAMES)} trường.")
print("HỆ THỐNG AI ĐÃ SẴN SÀNG!")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def tokenize_bm25(text: str):
    return re.findall(
        r"[\w]+",
        ViTokenizer.tokenize(clean_text(text).lower()),
        flags=re.UNICODE,
    )


def find_school_in_text(question: str) -> Optional[str]:
    normalized = normalize_text(question)
    # Tên đầy đủ luôn được ưu tiên.
    for school in ALL_SCHOOL_NAMES:
        name = normalize_text(school)
        if name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", normalized):
            return school

    # Tên rút gọn chỉ hợp lệ nếu câu hỏi có dấu hiệu nhắc đến trường,
    # hoặc toàn bộ câu trả lời chỉ là tên trường (ví dụ: "Bách khoa").
    has_school_marker = bool(
        re.search(r"\b(dai hoc|dh|truong|truong dai hoc)\b", normalized)
    )
    for alias in sorted(SCHOOL_ALIASES, key=len, reverse=True):
        if not alias:
            continue
        is_exact_short_answer = normalized == alias
        if not (has_school_marker or is_exact_short_answer):
            continue
        if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", normalized):
            matches = SCHOOL_ALIASES[alias]
            if len(matches) == 1:
                return next(iter(matches))
    return None


def looks_like_school_question(question: str) -> bool:
    q = normalize_text(question)
    return bool(re.search(r"\b(dai hoc|dh|truong)\b", q))


def extract_unsupported_school_phrase(question: str) -> Optional[str]:
    q = clean_text(question)
    # Chỉ kết luận trường ngoài phạm vi khi câu hỏi thể hiện rõ tên trường.
    patterns = [
        r"(?:trường\s+)?đại học\s+([^,?.!]+)",
        r"\bĐH\s+([^,?.!]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, q, flags=re.IGNORECASE)
        if match:
            phrase = match.group(1).strip()
            # Bỏ phần mở đầu phổ biến không thuộc tên trường.
            phrase = re.split(
                r"\b(có|đào tạo|học phí|điểm chuẩn|tuyển sinh|năm)\b",
                phrase,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            if phrase:
                return phrase
    return None


def predict_topic(question: str) -> str:
    q = normalize_text(question)

    # Quy tắc ưu tiên cho các ý định dễ bị nhầm trong dữ liệu hiện tại.
    if any(x in q for x in [
        "tin chi", "hoan thanh chuong trinh", "tot nghiep",
        "chuong trinh cu nhan", "thoi gian dao tao", "nganh nao",
        "co dao tao nganh", "dao tao nganh",
    ]):
        return TOPIC_LABELS_VI["chuong_trinh_dao_tao"]

    if any(x in q for x in [
        "diem chuan", "phuong thuc xet tuyen", "xet tuyen",
        "thi tot nghiep", "danh gia nang luc",
    ]):
        return TOPIC_LABELS_VI["tuyen_sinh_xet_tuyen"]

    if any(x in q for x in ["hoc phi", "hoc bong", "muc hoc phi"]):
        return TOPIC_LABELS_VI["hoc_phi_hoc_bong"]

    inputs = classifier_tokenizer(
        question,
        return_tensors="pt",
        truncation=True,
        max_length=config.get("max_length", 256),
    ).to(DEVICE)
    with torch.no_grad():
        logits = classifier_model(**inputs).logits
    pred_id = torch.argmax(logits, dim=-1).item()
    raw_label = str(label_encoder.inverse_transform([pred_id])[0])
    return TOPIC_LABELS_VI.get(raw_label, raw_label)


def is_cross_school_question(question: str) -> bool:
    q = normalize_text(question)
    return any(phrase in q for phrase in [
        "truong nao", "nhung truong nao", "cac truong nao",
        "liet ke cac truong", "nhung truong nao co",
        "truong nao co dao tao",
    ])


def requires_a_school(question: str) -> bool:
    q = normalize_text(question)
    if is_cross_school_question(question):
        return False
    specific_intents = [
        "hoc phi", "hoc bong", "diem chuan", "phuong thuc xet tuyen",
        "co dao tao nganh", "nganh ", "tin chi", "chuong trinh dao tao",
        "dieu kien tot nghiep", "thoi gian dao tao",
    ]
    return any(term in q for term in specific_intents)



def degree_filter(doc: Dict[str, Any], question: str) -> bool:

    q = normalize_text(question)

    title = normalize_text(str(doc.get("title", "")))
    text = normalize_text(str(doc.get("text", "")))
    title_text = title + " " + text

    # Nhận diện bậc đào tạo người dùng đang hỏi
    asks_master = any(
        x in q for x in [
            "thac si",
            "cao hoc",
            "sau dai hoc",
            "trinh do thac si"
        ]
    )

    asks_doctor = any(
        x in q for x in [
            "tien si",
            "nghien cuu sinh"
        ]
    )

    # Chỉ áp dụng mặc định bậc đại học cho câu hỏi về ngành đào tạo
    asks_major_list = any(
        x in q for x in [
            "dao tao nhung nganh nao",
            "dao tao cac nganh nao",
            "co nhung nganh nao",
            "nhung nganh hoc nao",
            "cac nganh hoc",
            "nganh dao tao"
        ]
    )

    if asks_master:
        if any(x in title_text for x in [
            "tien si",
            "nghien cuu sinh"
        ]):
            return False
        return True

    if asks_doctor:
        return True

    if asks_major_list:
        # Loại tài liệu chỉ dành cho đào tạo sau đại học
        master_only = any(
            x in title for x in [
                "thac si",
                "cao hoc",
                "sau dai hoc"
            ]
        )

        doctor_only = any(
            x in title for x in [
                "tien si",
                "nghien cuu sinh"
            ]
        )

        if master_only or doctor_only:
            return False

    return True



def hybrid_retrieval(question: str, school_filter: Optional[str] = None):
    top_k = int(config.get("top_k", 5))
    rrf_k = int(config.get("rrf_k", 60))
    bm25_w = float(config.get("bm25_weight", 1.0))
    dense_w = float(config.get("dense_weight", 1.0))
    candidate_k = min(150, len(documents))

    # 1. Truy xuất bằng BM25
    tokens = tokenize_bm25(question)
    bm25_scores = bm25.get_scores(tokens)

    bm25_results = [
        int(i) for i in np.argsort(bm25_scores)[::-1][:candidate_k]
    ]

    # 2. Truy xuất bằng Dense Retrieval
    q_emb = embedding_model.encode(
        ["query: " + question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    dense_scores = np.dot(corpus_embeddings, q_emb)

    dense_results = [
        int(i) for i in np.argsort(dense_scores)[::-1][:candidate_k]
    ]

    # 3. Lọc theo trường và bậc đào tạo
    allowed_indices = set(range(len(documents)))

    if school_filter:
        allowed_indices = {
            i for i, doc in enumerate(documents)
            if normalize_text(str(doc.get("school_name", "")))
            == normalize_text(school_filter)
        }

    allowed_indices = {
        i for i in allowed_indices
        if degree_filter(documents[i], question)
    }

    if not allowed_indices:
        return [], 0.0

    # 4. Xác định chủ đề câu hỏi
    q = normalize_text(question)

    topic_keywords = {
        "hoc_phi": [
            "hoc phi", "muc hoc phi", "muc thu",
            "don gia", "kinh phi dao tao",
            "hoc phi du kien"
        ],
        "hoc_bong": [
            "hoc bong", "khuyen khich hoc tap",
            "ho tro sinh vien", "tro cap"
        ],
        "tuyen_sinh": [
            "xet tuyen", "phuong thuc tuyen sinh",
            "phuong thuc xet tuyen", "diem chuan",
            "to hop mon", "chi tieu tuyen sinh"
        ],
        "chuong_trinh": [
            "chuong trinh dao tao", "nganh hoc",
            "mon hoc", "tin chi", "khung chuong trinh"
        ],
        "viec_lam": [
            "viec lam", "nghe nghiep", "co hoi viec lam",
            "vi tri viec lam"
        ],
        "quy_che": [
            "quy che", "quy dinh", "dieu kien",
            "thu tuc", "ho so"
        ]
    }

    detected_topic = None

    for topic, keywords in topic_keywords.items():
        if any(keyword in q for keyword in keywords):
            detected_topic = topic
            break

    # Nhận diện câu hỏi hỏi trường có đào tạo ngành cụ thể hay không
    major_question = bool(
        re.search(r"co\s+dao\s+tao\s+nganh+h?\b", q)
    )

    # Trích xuất tên ngành người dùng muốn hỏi
    major_match = re.search(
        r"nganh+h?\s+(.+?)(?:\s+(?:hay\s+)?khong)?$",
        q
    )

    requested_major = ""

    if major_question and major_match:
        requested_major = major_match.group(1).strip()

    # Đưa câu hỏi về ngành vào nhóm chương trình đào tạo
    if major_question:
        detected_topic = "chuong_trinh"

    # 5. Lọc tài liệu theo chủ đề câu hỏi
    topic_indices = set()

    for idx in allowed_indices:
        doc = documents[idx]

        doc_text = normalize_text(
            str(doc.get("title", "")) + " " +
            str(doc.get("text", ""))
        )
        # Nếu hỏi về một ngành cụ thể, tài liệu phải đề cập trực tiếp đến ngành đó
        if major_question and requested_major:
            if requested_major not in doc_text:
                continue

        if detected_topic == "hoc_phi":
            # Chỉ nhận tài liệu có nội dung thực sự liên quan học phí
            if not any(keyword in doc_text for keyword in topic_keywords["hoc_phi"]):
                continue

            # Không lấy tài liệu thạc sĩ khi câu hỏi không hỏi về thạc sĩ
            master_terms = [
                "thac si", "cao hoc", "sau dai hoc",
                "dao tao trinh do thac si"
            ]

            question_asks_master = any(
                term in q for term in master_terms
            )

            document_is_master = any(
                term in doc_text for term in master_terms
            )

            if document_is_master and not question_asks_master:
                continue

        elif detected_topic:
            # Với các chủ đề khác, tài liệu phải có từ khóa liên quan
            if not any(
                keyword in doc_text
                for keyword in topic_keywords[detected_topic]
            ):
                continue

        topic_indices.add(idx)

    # Nếu không có tài liệu đúng chủ đề thì không lấy tài liệu khác thay thế
    if detected_topic and not topic_indices:
        return [], max(
            [float(dense_scores[i]) for i in allowed_indices],
            default=0.0
        )

    if detected_topic:
        allowed_indices = topic_indices

    # 6. Tính điểm Weighted Reciprocal Rank Fusion
    # Chỉ xếp hạng các tài liệu đã qua bước lọc
    rrf_scores = {}

    filtered_bm25 = [
        idx for idx in bm25_results if idx in allowed_indices
    ]

    filtered_dense = [
        idx for idx in dense_results if idx in allowed_indices
    ]

    for rank, idx in enumerate(filtered_bm25, start=1):
        rrf_scores[idx] = (
            rrf_scores.get(idx, 0.0)
            + bm25_w / (rrf_k + rank)
        )

    for rank, idx in enumerate(filtered_dense, start=1):
        rrf_scores[idx] = (
            rrf_scores.get(idx, 0.0)
            + dense_w / (rrf_k + rank)
        )

    ranked = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # 7. Kiểm tra độ tương đồng và từ khóa nội dung
    min_dense = float(config.get("min_dense_score", 0.35))
    min_bm25 = float(config.get("min_bm25_score", 0.0))

    query_terms = {
        normalize_text(token)
        for token in tokenize_bm25(question)
        if len(normalize_text(token)) > 1
    }

    stop_terms = {
        "la", "bao", "nhieu", "nao", "co", "khong",
        "cho", "toi", "cua", "tai", "ve", "nam",
        "truong", "dai", "hoc", "chuong", "trinh"
    }

    query_terms -= stop_terms

    accepted = []

    for idx in ranked:
        dense_score = float(dense_scores[idx])
        bm25_score = float(bm25_scores[idx])

        doc_text = normalize_text(
            str(documents[idx].get("title", "")) + " " +
            str(documents[idx].get("text", ""))
        )

        overlap_count = sum(
            1 for term in query_terms
            if term in doc_text
        )

        required_overlap = 1 if len(query_terms) <= 3 else 2

        dense_match = dense_score >= min_dense

        lexical_match = (
            bm25_score > min_bm25
            and overlap_count >= required_overlap
        )

        if dense_match or lexical_match:
            accepted.append(idx)

        if len(accepted) >= top_k:
            break

    best_dense = max(
        [float(dense_scores[i]) for i in allowed_indices],
        default=0.0
    )

    return accepted, best_dense

def generate_answer(question: str, school_filter: Optional[str] = None):
    retrieved_indices, best_dense = hybrid_retrieval(question, school_filter)
    print("\n========== DEBUG RETRIEVAL ==========")
    print("CÂU HỎI:", question)
    print("TRƯỜNG ĐANG LỌC:", school_filter)
    print("SỐ TÀI LIỆU TÌM ĐƯỢC:", len(retrieved_indices))

    for i, idx in enumerate(retrieved_indices, start=1):
        doc = documents[idx]

        print(f"\n--- TÀI LIỆU {i} ---")
        print("TRƯỜNG:", doc.get("school_name"))
        print("TIÊU ĐỀ:", doc.get("title"))
        print("NỘI DUNG:", str(doc.get("text", ""))[:1500])

    print("====================================\n")

    if not retrieved_indices:
        return (
            "Mình chưa tìm thấy tài liệu đủ liên quan để trả lời câu hỏi này "
            "trong cơ sở dữ liệu hiện tại. Bạn có thể thử diễn đạt cụ thể hơn "
            "hoặc hỏi về nội dung khác mà hệ thống có dữ liệu.",
            [],
        )

    contexts = []
    sources = []
    for rank, doc_index in enumerate(retrieved_indices, start=1):
        doc = documents[doc_index]
        contexts.append(
            f"[Tài liệu {rank}]\n"
            f"Trường: {doc.get('school_name', 'Không rõ')}\n"
            f"Tiêu đề: {doc.get('title', 'Không có tiêu đề')}\n"
            f"Nội dung: {str(doc.get('text', ''))[:1800]}"
        )
        if rank <= 3:
            source_name = (
            f"{doc.get('school_name', 'Không rõ')} - "
            f"{doc.get('title', 'Không có tiêu đề')}"
        )

            if source_name not in sources and len(sources) < 3:
                sources.append(source_name)

    context_text = "\n\n".join(contexts)

    
    system_prompt = (
        "Bạn là trợ lý tư vấn tuyển sinh đại học. "
        "Nhiệm vụ của bạn là đọc tài liệu tham khảo và trả lời chính xác câu hỏi của người dùng. "

        "I. QUY TẮC SỬ DỤNG TÀI LIỆU: "
        "1. Đọc kỹ các tài liệu tham khảo trước khi trả lời. "
        "2. Chỉ sử dụng thông tin có trong tài liệu được cung cấp. "
        "3. Ưu tiên tài liệu có nội dung liên quan trực tiếp đến câu hỏi. "
        "4. Có thể tổng hợp thông tin từ nhiều tài liệu thuộc cùng một trường. "
        "5. Không sử dụng thông tin của trường khác để trả lời. "
        "6. Không tự suy đoán, sáng tạo hoặc bổ sung thông tin không có trong tài liệu. "
        "7. Nếu tài liệu chỉ cung cấp một phần thông tin, hãy trả lời phần có căn cứ. "
        "8. Nếu không tìm thấy thông tin cần thiết, hãy nói rõ nội dung chưa được cung cấp. "
        "9. Nếu các tài liệu có thông tin mâu thuẫn, phải nêu rõ sự khác biệt. "
        "10. Không tự hoàn thành câu văn hoặc số liệu bị thiếu trong tài liệu. "

        "II. QUY TẮC XỬ LÝ NĂM VÀ THỜI GIAN: "
        "1. Giữ nguyên năm học, năm tuyển sinh và thời gian được ghi trong tài liệu. "
        "2. Nếu có nhiều tài liệu thuộc các năm khác nhau, phải phân biệt rõ từng năm. "
        "3. Không sử dụng thông tin của năm cũ để khẳng định là thông tin của năm hiện tại. "
        "4. Không tự suy đoán năm áp dụng nếu tài liệu không cung cấp. "

        "III. QUY TẮC TRẢ LỜI THEO CHỦ ĐỀ: "
        "1. Đối với học phí: trình bày mức học phí, chương trình đào tạo, năm học và đơn vị tính nếu có. "
        "2. Đối với học bổng: trình bày tên học bổng, đối tượng, điều kiện, giá trị và nguồn tài trợ nếu tài liệu có cung cấp. "
        "3. Đối với phương thức xét tuyển: trình bày từng phương thức riêng biệt, gồm tên phương thức và điều kiện xét tuyển nếu có. "
        "4. Đối với điểm chuẩn: trình bày ngành, năm tuyển sinh, phương thức xét tuyển và mức điểm nếu có. "
        "5. Đối với chương trình đào tạo: trình bày tên chương trình, ngành đào tạo, thời gian đào tạo và đặc điểm chương trình nếu có. "
        "6. Chỉ sử dụng cách phân loại phù hợp với chủ đề người dùng đang hỏi. "
        "7. Không sử dụng tiêu đề Phương thức 1, Phương thức 2 khi trả lời về học bổng, học phí hoặc chương trình đào tạo. "
        "8. Không tạo thêm các tiêu chí như số lượng, điểm danh, mức học phí nếu tài liệu không đề cập. "
        "9. Không bắt buộc phải có đủ tất cả các thuộc tính trong một câu trả lời. "
        "10. Chỉ trình bày những nội dung thực sự có căn cứ trong tài liệu. "

        "IV. QUY TẮC XỬ LÝ HỌC PHÍ: "
        "1. Đọc kỹ đơn vị tính được ghi trong tài liệu. "
        "2. Nếu đơn vị là 1.000 đồng, phải hiểu số liệu là nghìn đồng. "
        "Ví dụ: 29,000 tương đương 29.000.000 đồng. "
        "3. Không tự ý thay đổi đơn vị hoặc giá trị học phí. "
        "4. Giữ nguyên năm học tương ứng với từng mức học phí. "
        "5. Nếu tài liệu có bảng học phí nhiều năm, trình bày đúng mức phí của từng năm. "
        "6. Không tự kết hợp hoặc tạo ra tên chương trình đào tạo. "
        "7. Không sử dụng tài liệu đào tạo thạc sĩ để trả lời học phí chương trình đại học. "
        "8. Chỉ lấy thông tin học phí trực tiếp liên quan đến chương trình người dùng hỏi. "

        "V. QUY TẮC TỔNG HỢP VÀ CHỐNG LẶP: "
        "1. Khi nhiều tài liệu chứa cùng một thông tin, chỉ trình bày thông tin đó một lần. "
        "2. Không lặp lại cùng một nội dung dưới nhiều tiêu đề khác nhau. "
        "3. Không sao chép nguyên văn nhiều đoạn trùng lặp từ các tài liệu. "
        "4. Không tạo ra tiêu đề hoặc gạch đầu dòng chỉ để làm câu trả lời dài hơn. "
        "5. Không được tự tạo nội dung để điền vào các mục không có dữ liệu. "
        "6. Không lặp lại câu, cụm từ hoặc gạch đầu dòng trong câu trả lời. "
        "7. Khi đã trình bày hết thông tin liên quan, phải kết thúc câu trả lời. "

        "VI. QUY TẮC ĐỊNH DẠNG: "
        "1. Trả lời bằng tiếng Việt, rõ ràng, dễ hiểu và đúng trọng tâm. "
        "2. Sử dụng tiêu đề ngắn để phân chia nội dung khi cần thiết. "
        "3. Sử dụng dấu gạch đầu dòng để trình bày các thông tin chi tiết. "
        "4. Mỗi loại thông tin được trình bày thành một mục riêng khi có nhiều loại. "
        "5. Không viết toàn bộ câu trả lời thành một đoạn văn dài. "
        "6. Không sử dụng tiêu đề không liên quan đến câu hỏi. "
        "7. Ưu tiên câu trả lời đầy đủ nhưng ngắn gọn, không diễn giải dư thừa. "

        "VII. QUY TẮC ĐẦU RA: "
        "1. Chỉ xuất câu trả lời cuối cùng cho người dùng. "
        "2. Không trình bày các bước phân tích hoặc suy luận nội bộ. "
        "3. Không liệt kê nội dung như Tài liệu 1, Tài liệu 2 để phân tích. "
        "4. Không trình bày các mục như nội dung chính, tổng hợp tài liệu, "
        "loại bỏ thông tin hoặc quá trình xử lý. "
        "5. Nếu không có thông tin xác nhận, phải nói rõ chưa tìm thấy "
        "thông tin trong cơ sở dữ liệu. "
        "6. Không được kết luận trường có hoặc không đào tạo một ngành "
        "chỉ dựa trên việc thiếu tài liệu. "
    )



    user_prompt = (
        f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
        f"CÂU HỎI CỦA NGƯỜI DÙNG: {question}\n\n"

        "Hãy đọc tài liệu và trả lời trực tiếp câu hỏi của người dùng.\n\n"

        "YÊU CẦU:\n"
        "- Chỉ sử dụng thông tin có trong tài liệu tham khảo.\n"
        "- Chỉ trả lời nội dung liên quan trực tiếp đến câu hỏi.\n"
        "- Không tự suy đoán hoặc bổ sung thông tin không có căn cứ.\n"
        "- Nếu tài liệu không có thông tin cần thiết, hãy nói rõ "
        "chưa tìm thấy thông tin trong cơ sở dữ liệu.\n"
        "- Không được khẳng định trường không đào tạo một ngành "
        "chỉ vì không tìm thấy tài liệu.\n"
        "- Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu.\n"
        "- Chỉ xuất câu trả lời cuối cùng, không trình bày quá trình phân tích."
    )



    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = generation_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = generation_tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
        add_special_tokens=False
    ).to(DEVICE)

    print("SỐ TOKEN ĐẦU VÀO:", inputs["input_ids"].shape[1])

    with torch.no_grad():
        outputs = generation_model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,
            repetition_penalty=1.05
        )

    generated_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    answer = generation_tokenizer.decode(
        generated_tokens, skip_special_tokens=True
    ).strip()
    print("\n========== DEBUG GENERATION ==========")
    print("CÂU HỎI:", question)
    print("CÂU TRẢ LỜI CỦA QWEN:", answer)

    print("\n========== CONTEXT ĐƯA VÀO QWEN ==========")
    print(context_text)
    print("========================================\n")

    if not answer:
        return (
            "Mình chưa tìm thấy đủ thông tin trong tài liệu để đưa ra câu trả lời chính xác.",
            [],
        )
    return answer, sources


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"


# Bộ nhớ phiên chạy trong RAM. Khi khởi động lại server, phiên sẽ được làm mới.
SESSIONS: Dict[str, Dict[str, Any]] = {}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "documents": len(documents),
        "schools": len(ALL_SCHOOL_NAMES),
    }


@app.get("/api/schools")
async def get_schools():
    return {"schools": ALL_SCHOOL_NAMES}


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    raw_question = clean_text(req.message)
    if not raw_question:
        return {"topic": "", "reply": "Vui lòng nhập câu hỏi tuyển sinh.", "sources": []}

    session_id = clean_text(req.session_id) or "default"
    session = SESSIONS.setdefault(
        session_id,
        {"school": None, "pending_question": None},
    )

    mentioned_school = find_school_in_text(raw_question)
    unsupported_phrase = extract_unsupported_school_phrase(raw_question)

    # Nếu người dùng nêu rõ một trường không có trong corpus, không truy xuất
    # tài liệu của trường khác để trả lời thay thế.
    if unsupported_phrase and not mentioned_school and looks_like_school_question(raw_question):
        session["school"] = None
        session["pending_question"] = None
        return {
            "topic": predict_topic(raw_question),
            "reply": (
                f"Hiện tại, hệ thống chưa có dữ liệu về {unsupported_phrase} "
                "trong cơ sở dữ liệu nên chưa thể cung cấp thông tin chính xác. "
                "Bạn vui lòng chọn một trường trong danh sách trường mà hệ thống hỗ trợ."
            ),
            "sources": [],
        }

    # Người dùng vừa trả lời tên trường sau khi chatbot hỏi bổ sung.
    if mentioned_school and session.get("pending_question"):
        question = session["pending_question"] + " tại " + mentioned_school
        session["pending_question"] = None
        session["school"] = mentioned_school
    else:
        question = raw_question
        if mentioned_school:
            session["school"] = mentioned_school

    # Câu hỏi dạng "trường nào..." cần tìm trên toàn bộ các trường,
    # không được bó hẹp vào trường đang lưu từ lượt hội thoại trước.
    school_filter = None if is_cross_school_question(raw_question) else session.get("school")

    if not mentioned_school and not school_filter and requires_a_school(raw_question):
        session["pending_question"] = raw_question
        return {
            "topic": predict_topic(raw_question),
            "reply": (
                "Bạn muốn tra cứu thông tin này cho trường đại học nào ạ? "
                "Bạn vui lòng cho biết tên trường để mình tìm đúng tài liệu."
            ),
            "sources": [],
        }

    topic = predict_topic(question)
    reply, sources = generate_answer(question, school_filter=school_filter)
    return {"topic": topic, "reply": reply, "sources": sources}
