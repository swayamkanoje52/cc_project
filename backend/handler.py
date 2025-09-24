import json
import os
import re
import time
import uuid
import base64
import requests
import boto3

# ---------- Defaults ----------
# Sentiment (text classification)
HF_URL_DEFAULT = (
    "https://api-inference.huggingface.co/models/"
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)
# Summarizer
SUM_URL_DEFAULT = (
    "https://api-inference.huggingface.co/models/sshleifer/distilbart-cnn-12-6"
)
# Image classifier (ImageNet-1k)
IMG_URL_DEFAULT = (
    "https://api-inference.huggingface.co/models/google/vit-base-patch16-224"
)
# Image captioning (BLIP)
CAP_URL_DEFAULT = (
    "https://api-inference.huggingface.co/models/Salesforce/blip-image-captioning-base"
)

STOPWORDS = set(
    """
    a an and are as at be but by for from has have i in is it its of on or that the this to was were will with you your
    """.split()
)

_smrt = boto3.client("sagemaker-runtime")
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "4096"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))  # 5 MB

# ---------- Utilities ----------
def _resp(code: int, body: dict) -> dict:
    return {
        "statusCode": code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }

def health(event, context):
    return _resp(
        200,
        {
            "ok": True,
            "service": "ai-model-hosting",
            "region": os.environ.get("AWS_REGION", "unknown"),
            "timestamp": int(time.time()),
        },
    )

def _get_hf_url() -> str:
    return os.getenv("HF_API_URL") or HF_URL_DEFAULT

def _get_sum_url() -> str:
    return os.getenv("HF_SUMMARY_API_URL") or SUM_URL_DEFAULT

def _get_img_url() -> str:
    return os.getenv("HF_IMAGE_API_URL") or IMG_URL_DEFAULT

def _get_cap_url() -> str:
    return os.getenv("HF_CAPTION_API_URL") or CAP_URL_DEFAULT

def _get_hf_token() -> str:
    # Using deploy-time env var (Option A)
    # (Optional future: fetch from SSM at runtime)
    return os.getenv("HF_TOKEN", "")

def _get_sm_endpoint() -> str:
    return os.getenv("SENTIMENT_ENDPOINT", "").strip()

# ---------- Hugging Face: sentiment ----------
def _hf_call(text: str, timeout=10):
    url = _get_hf_url()
    token = _get_hf_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    payload = {"inputs": text}
    for _ in range(3):
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if r.status_code == 503:
            time.sleep(1.2); continue
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data
        if isinstance(data, list) and data and isinstance(data[0], list):
            return data[0]
        raise RuntimeError(f"Unexpected HF response: {str(data)[:120]}")
    raise RuntimeError("HF API retries exhausted")

# ---------- Hugging Face: summarize ----------
def _hf_summarize(text: str, max_len=160, min_len=40, timeout=15):
    url = _get_sum_url()
    token = _get_hf_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    payload = {"inputs": text, "parameters": {"max_length": max_len, "min_length": min_len, "do_sample": False}}
    for _ in range(3):
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if r.status_code == 503:
            time.sleep(1.2); continue
        r.raise_for_status()
        data = r.json()
        # Usually: [{"summary_text": "..."}]
        if isinstance(data, list) and data and isinstance(data[0], dict) and "summary_text" in data[0]:
            return data[0]["summary_text"]
        if isinstance(data, dict) and "summary_text" in data:
            return data["summary_text"]
        raise RuntimeError(f"Unexpected HF summarize response: {str(data)[:120]}")
    raise RuntimeError("HF summarization retries exhausted")

# ---------- Hugging Face: image classify ----------
def _hf_image_classify(image_bytes: bytes, top_k=3, timeout=15):
    url = _get_img_url()
    token = _get_hf_token()
    headers = {
        "Authorization": f"Bearer {token}" if token else "",
        "Content-Type": "application/octet-stream",
    }
    for _ in range(3):
        r = requests.post(url, headers=headers, data=image_bytes, timeout=timeout)
        if r.status_code == 503:
            time.sleep(1.2); continue
        r.raise_for_status()
        data = r.json()  # [{"label": "...", "score": 0.99}, ...]
        if isinstance(data, list):
            data.sort(key=lambda d: float(d.get("score", 0)), reverse=True)
            return data[:top_k]
        raise RuntimeError(f"Unexpected HF image response: {str(data)[:120]}")
    raise RuntimeError("HF image retries exhausted")

# ---------- Hugging Face: image caption ----------
def _hf_image_caption(image_bytes: bytes, timeout=20) -> str:
    url = _get_cap_url()
    token = _get_hf_token()
    headers = {
        "Authorization": f"Bearer {token}" if token else "",
        "Content-Type": "application/octet-stream",
    }
    for _ in range(3):
        r = requests.post(url, headers=headers, data=image_bytes, timeout=timeout)
        if r.status_code == 503:
            time.sleep(1.2); continue
        r.raise_for_status()
        data = r.json()  # [{"generated_text": "..."}] for BLIP
        if isinstance(data, list) and data and isinstance(data[0], dict):
            text = data[0].get("generated_text")
            if isinstance(text, str):
                return text.strip()
        if isinstance(data, dict) and "generated_text" in data:
            return str(data["generated_text"]).strip()
        raise RuntimeError(f"Unexpected HF caption response: {str(data)[:120]}")
    raise RuntimeError("HF caption retries exhausted")

# ---------- SageMaker (unused for now) ----------
def _sm_call(endpoint_name: str, text: str):
    payload = json.dumps({"inputs": text})
    resp = _smrt.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Body=payload,
    )
    data = json.loads(resp["Body"].read().decode("utf-8"))
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data
    if isinstance(data, list) and data and isinstance(data[0], list):
        return data[0]
    raise RuntimeError(f"Unexpected SM response: {str(data)[:120]}")

def _get_probs(text: str):
    endpoint = _get_sm_endpoint()
    if endpoint:
        outs = _sm_call(endpoint, text); src = "sagemaker"
    else:
        outs = _hf_call(text); src = "huggingface"
    probs = {d["label"].upper(): float(d["score"]) for d in outs}
    return probs.get("POSITIVE", 0.0), probs.get("NEGATIVE", 0.0), src

# ---------- Explainability helpers ----------
def _candidate_words(text: str, max_words=8):
    words = re.findall(r"[A-Za-z']+", text.lower())
    uniq, seen = [], set()
    for w in words:
        if w in STOPWORDS or len(w) <= 2: continue
        if w not in seen:
            seen.add(w); uniq.append(w)
        if len(uniq) >= max_words: break
    return uniq

def _explain_top_words(text: str, pred_label: str, base_pos: float, base_neg: float):
    out = []
    for w in _candidate_words(text, max_words=8):
        masked = re.sub(rf"\b{re.escape(w)}\b", "", text, flags=re.IGNORECASE)
        try:
            pos2, neg2, _ = _get_probs(masked)
        except Exception:
            continue
        base = base_pos if pred_label == "POSITIVE" else base_neg
        now = pos2 if pred_label == "POSITIVE" else neg2
        out.append({"word": w, "weight": round(base - now, 4)})
    out.sort(key=lambda d: abs(d["weight"]), reverse=True)
    return out[:8]

# ---------- Fallback lexicon ----------
POSITIVE = {"good","great","excellent","amazing","love","loved","lovely","like","liked","awesome","wonderful","fantastic","nice","enjoy","enjoyed","happy","satisfied","superb","brilliant","cool","perfect","best"}
NEGATIVE = {"bad","terrible","awful","hate","hated","dislike","disliked","worst","poor","horrible","boring","slow","buggy","broken","sad","angry","issue","issues","problem","problems","disappointed","disappointing"}

def _fallback_rule_based(text: str):
    tokens = re.findall(r"[a-z']+", text.lower())
    pos_hits = [w for w in tokens if w in POSITIVE]
    neg_hits = [w for w in tokens if w in NEGATIVE]
    raw = len(pos_hits) - len(neg_hits)
    n = max(1, len(tokens))
    score_norm = raw / n
    if score_norm > 0.02: label = "POSITIVE"
    elif score_norm < -0.02: label = "NEGATIVE"
    else: label = "NEUTRAL"
    confidence = min(0.99, 0.5 + abs(score_norm) * 5)
    contrib = []
    for w in pos_hits:
        contrib.append({"word": w, "weight": round(1 / len(pos_hits), 3) if pos_hits else 0})
    for w in neg_hits:
        contrib.append({"word": w, "weight": round(-1 / len(neg_hits), 3) if neg_hits else 0})
    return label, round(confidence, 3), contrib[:8]

# ---------- Routes ----------
def sentiment(event, context):
    t0 = time.time()
    try:
        body = json.loads(event.get("body") or "{}")
        text = (body.get("text") or "").strip()
        explain = bool(body.get("explain"))
        req_id = body.get("requestId") or str(uuid.uuid4())

        if not text:
            return _resp(400, {"ok": False, "error": "Provide 'text' in JSON body", "requestId": req_id})
        if len(text) > MAX_TEXT_CHARS:
            return _resp(413, {"ok": False, "error": f"Text too long; max {MAX_TEXT_CHARS} chars", "requestId": req_id})

        try:
            pos, neg, source = _get_probs(text)
            label = "POSITIVE" if pos > neg else "NEGATIVE"
            if abs(pos - 0.5) <= 0.1:
                label = "NEUTRAL"
            score = round(max(pos, neg), 4)
            top_words = []
            if explain and label != "NEUTRAL":
                top_words = _explain_top_words(text, label, pos, neg)
            result = {
                "label": label,
                "score": score,
                "top_words": top_words,
                "requestId": req_id,
                "model": "distilbert-sst2",
                "source": source,
                "source_url": _get_hf_url() if source == "huggingface" else f"sm:{_get_sm_endpoint()}",
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "info", "event": "predict", **result}))
            return _resp(200, result)
        except Exception as backend_err:
            label, conf, contrib = _fallback_rule_based(text)
            result = {
                "label": label,
                "score": conf,
                "top_words": contrib,
                "requestId": req_id,
                "model": "rule-lexicon-v1",
                "source": "fallback",
                "note": f"Backend unavailable: {type(backend_err).__name__}",
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "warn", "event": "predict_fallback", **result}))
            return _resp(200, result)
    except Exception as e:
        print(json.dumps({"lvl": "error", "event": "unhandled", "error": f"{type(e).__name__}: {e}"}))
        return _resp(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

def summarize(event, context):
    t0 = time.time()
    try:
        body = json.loads(event.get("body") or "{}")
        text = (body.get("text") or "").strip()
        max_len = int(body.get("max_len") or 160)
        min_len = int(body.get("min_len") or 40)
        req_id = body.get("requestId") or str(uuid.uuid4())

        if not text:
            return _resp(400, {"ok": False, "error": "Provide 'text' in JSON body", "requestId": req_id})
        if len(text) > 8000:
            text = text[:8000]

        try:
            summary = _hf_summarize(text, max_len=max_len, min_len=min_len)
            result = {
                "summary": summary,
                "requestId": req_id,
                "model": "distilbart-cnn-12-6",
                "source": "huggingface",
                "source_url": _get_sum_url(),
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "info", "event": "summarize", **result}))
            return _resp(200, result)
        except Exception as backend_err:
            sents = re.split(r"(?<=[.!?])\s+", text)
            lead3 = " ".join(sents[:3]).strip()[:max_len*6] or text[:max_len*6]
            result = {
                "summary": lead3,
                "requestId": req_id,
                "model": "lead-3-fallback",
                "source": "fallback",
                "note": f"Backend unavailable: {type(backend_err).__name__}",
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "warn", "event": "summarize_fallback", **result}))
            return _resp(200, result)
    except Exception as e:
        print(json.dumps({"lvl": "error", "event": "unhandled_summarize", "error": f"{type(e).__name__}: {e}"}))
        return _resp(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

def image(event, context):
    t0 = time.time()
    try:
        body = json.loads(event.get("body") or "{}")
        data_url = (body.get("image_base64") or "").strip()
        top_k = int(body.get("top_k") or 3)
        req_id = body.get("requestId") or str(uuid.uuid4())

        if not data_url:
            return _resp(400, {"ok": False, "error": "Provide 'image_base64' in JSON body", "requestId": req_id})

        # Accept both "data:image/png;base64,AAAA..." and raw base64
        if "," in data_url and ";base64" in data_url:
            b64 = data_url.split(",", 1)[1]
        else:
            b64 = data_url

        try:
            img_bytes = base64.b64decode(b64, validate=True)
        except Exception:
            return _resp(400, {"ok": False, "error": "Invalid base64 image", "requestId": req_id})

        if len(img_bytes) > MAX_IMAGE_BYTES:
            return _resp(413, {"ok": False, "error": f"Image too large; max {MAX_IMAGE_BYTES} bytes", "requestId": req_id})

        try:
            preds = _hf_image_classify(img_bytes, top_k=top_k)
            result = {
                "top": [{"label": p.get("label"), "score": round(float(p.get("score", 0)), 4)} for p in preds],
                "requestId": req_id,
                "model": "vit-base-patch16-224",
                "source": "huggingface",
                "source_url": _get_img_url(),
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "info", "event": "image", **result}))
            return _resp(200, result)
        except Exception as backend_err:
            result = {
                "top": [],
                "requestId": req_id,
                "model": "none",
                "source": "fallback",
                "note": f"Backend unavailable: {type(backend_err).__name__}",
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "warn", "event": "image_fallback", **result}))
            return _resp(200, result)
    except Exception as e:
        print(json.dumps({"lvl": "error", "event": "unhandled_image", "error": f"{type(e).__name__}: {e}"}))
        return _resp(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

def caption(event, context):
    t0 = time.time()
    try:
        body = json.loads(event.get("body") or "{}")
        data_url = (body.get("image_base64") or "").strip()
        req_id = body.get("requestId") or str(uuid.uuid4())

        if not data_url:
            return _resp(400, {"ok": False, "error": "Provide 'image_base64' in JSON body", "requestId": req_id})

        if "," in data_url and ";base64" in data_url:
            b64 = data_url.split(",", 1)[1]
        else:
            b64 = data_url

        try:
            img_bytes = base64.b64decode(b64, validate=True)
        except Exception:
            return _resp(400, {"ok": False, "error": "Invalid base64 image", "requestId": req_id})

        if len(img_bytes) > MAX_IMAGE_BYTES:
            return _resp(413, {"ok": False, "error": f"Image too large; max {MAX_IMAGE_BYTES} bytes", "requestId": req_id})

        try:
            text = _hf_image_caption(img_bytes)
            result = {
                "caption": text,
                "requestId": req_id,
                "model": "blip-image-captioning-base",
                "source": "huggingface",
                "source_url": _get_cap_url(),
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "info", "event": "caption", **result}))
            return _resp(200, result)
        except Exception as backend_err:
            # Fallback: try classifier and stitch a simple sentence
            try:
                preds = _hf_image_classify(img_bytes, top_k=3)
                labels = ", ".join(p.get("label") for p in preds if "label" in p) or "something"
                fallback_text = f"An image that looks like: {labels}."
            except Exception:
                fallback_text = "An image (no caption available)."
            result = {
                "caption": fallback_text,
                "requestId": req_id,
                "model": "caption-fallback",
                "source": "fallback",
                "note": f"Backend unavailable: {type(backend_err).__name__}",
                "latency_ms": int((time.time() - t0) * 1000),
            }
            print(json.dumps({"lvl": "warn", "event": "caption_fallback", **result}))
            return _resp(200, result)
    except Exception as e:
        print(json.dumps({"lvl": "error", "event": "unhandled_caption", "error": f"{type(e).__name__}: {e}"}))
        return _resp(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
