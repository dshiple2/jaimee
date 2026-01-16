import sounddevice as sd
import numpy as np
import queue
import whisper
from transformers import pipeline
from youtube_search import YoutubeSearch
from sentence_transformers import SentenceTransformer, util
import json
import threading

# -----------------------------
# CONFIG
# -----------------------------

VIDEO_KEYWORDS = [
    "video", "clip", "pull up", "look up", "have you seen",
    "on youtube", "tiktok", "viral", "meme"
]

RATE = 16000
CHUNK_SEC = 20
CHUNK_SIZE = RATE * CHUNK_SEC

audio_q = queue.Queue()

# -----------------------------
# LOAD MODELS
# -----------------------------

print("Loading Whisper model…")
whisper_model = whisper.load_model("base")

print("Loading summarizer…")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

print("Loading embedding model…")
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# VIDEO SEARCH PIPELINE
# -----------------------------

def detect_video_mentions(text):
    lines = text.split(".")
    found = []
    for line in lines:
        if any(k in line.lower() for k in VIDEO_KEYWORDS):
            found.append(line.strip())
    return found

def make_query(description):
    summary = summarizer(
        description,
        max_length=50,
        min_length=5,
        do_sample=False
    )[0]["summary_text"]
    return summary

def search_youtube(query, limit=10):
    results = YoutubeSearch(query, max_results=limit).to_dict()
    normalized = []
    for r in results:
        normalized.append({
            "title": r["title"],
            "description": r.get("long_desc") or "",
            "link": "https://www.youtube.com" + r["url_suffix"],
            "thumbnails": [{"url": r["thumbnails"][0]}]
        })
    return normalized

def rank_candidates(description, candidates):
    desc_vec = embedder.encode(description)
    scored = []
    for c in candidates:
        title = c.get("title") or ""
        desc = c.get("description") or ""
        vec = embedder.encode(title + " " + desc)
        score = float(util.cos_sim(desc_vec, vec))
        scored.append((score, c))
    return sorted(scored, key=lambda x: -x[0])

def output_results(ranked):
    output = []
    for score, video in ranked[:10]:
        output.append({
            "score": score,
            "title": video["title"],
            "url": video["link"],
            "thumbnail": video["thumbnails"][0]["url"]
        })
    with open("results.json", "w") as f:
        json.dump(output, f, indent=2)

def handle_video_detection(mention):
    print("\n🔥 VIDEO MENTION DETECTED:", mention)
    query = make_query(mention)
    print("🔍 Query:", query)

    candidates = search_youtube(query)
    ranked = rank_candidates(mention, candidates)
    output_results(ranked)
    print("➡ Results written to results.json\n")


# -----------------------------
# REAL-TIME MICROPHONE STREAMING
# -----------------------------

def audio_callback(indata, frames, time, status):
    if status:
        print("Audio status:", status)
    audio_q.put(indata.copy())

def start_listening():
    print("🎙️ Starting real-time Whisper listening…")
    print("Speak naturally. Mention a video to trigger a search.\n")

    buffer = []

    with sd.InputStream(callback=audio_callback, channels=1, samplerate=RATE):
        while True:
            chunk = audio_q.get()
            buffer.append(chunk)

            if len(buffer) * len(buffer[0]) >= CHUNK_SIZE:
                # Combine chunks into one chunk of audio
                audio_chunk = np.concatenate(buffer, axis=0)
                audio_float32 = audio_chunk.flatten().astype(np.float32)

                # Transcribe
                result = whisper_model.transcribe(audio_float32, fp16=False)
                text = result["text"].strip()

                if text:
                    print("🗣️ Transcript:", text)

                    mentions = detect_video_mentions(text)
                    if mentions:
                        # Run search on a separate thread so transcription continues
                        threading.Thread(
                            target=handle_video_detection,
                            args=(mentions[0],)
                        ).start()

                buffer = []


if __name__ == "__main__":
    start_listening()
