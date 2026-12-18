# app.py — FREE backend for Sajib's Content AI Agent app.
#
# Pure Python standard library (no pip installs), so it runs free on
# Render/Railway free tiers and on any small server.
#
# Endpoints:
#   GET  /health   -> status, which keys are set (never the keys), model
#   POST /analyze  -> {youtube_channel_url} : Director + 9 analysis agents
#                     study the public channel, Quality agent reviews,
#                     returns a structured Bangla report.
#   POST /sample   -> {analysis_report?, topic?} : Sample Man team builds
#                     topic/script/title/tags/description/thumbnail prompt.
#   POST /chat     -> {message, history?} : Sajib AI online chat (Gemini).
#   POST /image    -> {prompt, mode?} : Sajib AI image / thumbnail
#                     generation (Gemini image, Pollinations fallback).
#   POST /image-edit -> {prompt, image_base64, mime?} : AI-edit an
#                     uploaded image with Gemini's image model.
#   POST /code     -> {prompt} : Claude-style code generation, returns
#                     {title, language, filename, code, explanation}.
#   POST /tts      -> {text, voice?} : Bangla/English voice (Gemini
#                     TTS, free Google Translate TTS fallback).
#
# Secrets come ONLY from environment variables:
#   GEMINI_API_KEY   (free tier from Google AI Studio) — required for AI
#   YOUTUBE_API_KEY  (free quota) — optional; RSS/yt-dlp fallback is used
#   GEMINI_MODEL     optional, default gemini-flash-latest, with 404 fallbacks
#   MOCK=1           canned replies for testing without any key
#   PORT             set by the host

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENTS = {a["id"]: a for a in json.loads((HERE / "agents.json").read_text())}
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
YOUTUBE_KEY = os.environ.get("YOUTUBE_API_KEY", "").strip()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
# Some API keys/projects cannot use every model name (404 NOT_FOUND, e.g.
# gemini-2.5-flash-lite on Sajib's key). Try the configured model first,
# then these fallbacks in order; remember whichever one works so later
# agent calls in the same process skip the dead names.
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-latest",
                   "gemini-2.0-flash", "gemini-2.5-flash"]
# Fallbacks first: a stale GEMINI_MODEL env (gemini-2.5-flash-lite) 404s
# on new keys, so the known-good new-user model must be tried before it.
MODELS = list(dict.fromkeys(FALLBACK_MODELS + [MODEL]))
_active_model = None
MOCK = os.environ.get("MOCK", "") == "1"

ANALYSIS_TEAM = [
    "ana_thumbnail", "ana_title", "ana_tag", "ana_description",
    "ana_video_text", "ana_frame", "ana_subtitle", "ana_effect", "ana_music",
]
# Sample team steps: (agent id, what to produce, output key)
SAMPLE_STEPS = [
    ("topic_research", "১০টা টপিক আইডিয়া, সেরা ১টা বেছে কারণসহ", "topics"),
    ("script_writer", "সেরা টপিকের পুরো স্ক্রিপ্ট, প্রথম ৩ সেকেন্ডে শক্ত হুকসহ", "script"),
    ("title_agent", "৫টা টাইটেল অপশন, সেরাটা চিহ্নিত করে", "titles"),
    ("thumbnail_creator", "থাম্বনেইলের বিস্তারিত প্রম্পট: ছবি, ৩-৪ শব্দের বড় বাংলা লেখা, রং", "thumbnail_prompt"),
    ("tag_agent", "১২-১৫টা ট্যাগ, বাংলা + English", "tags"),
    ("description_agent", "ডেসক্রিপশন: প্রথম ২ লাইনে হুক, প্রশ্ন CTA, ৩-৫ হ্যাশট্যাগ", "description"),
    ("music_sfx", "ব্যাকগ্রাউন্ড মিউজিক ও SFX পরিকল্পনা, কোন সেকেন্ডে কী", "music_sfx"),
    ("editor", "এডিট পরিকল্পনা: সিন অনুযায়ী কাট, সাবটাইটেল, ইফেক্ট", "edit_plan"),
    ("video_creator", "ভিডিও তৈরির ধাপে ধাপে নির্দেশনা (দৃশ্য তালিকা)", "video_plan"),
]


class NoKeyError(Exception):
    """Raised when GEMINI_API_KEY is missing; message is shown to Sajib."""


def gemini(system_prompt: str, user_text: str, max_tokens: int = 2048,
           timeout: int = 60, rounds: int = 3) -> str:
    """One Gemini call with model fallbacks. Returns plain text reply.

    Model names differ per key/project age: older names 404 on new keys
    ("no longer available to new users"), and the current model can
    503 under high demand. So try each candidate model, retry the whole
    list up to 3 rounds with a short pause, and remember whichever
    model worked for the rest of this process.
    """
    if MOCK:
        return f"[MOCK] {system_prompt[:40]}... -> নমুনা উত্তর: {user_text[:80]}"
    if not GEMINI_KEY:
        raise NoKeyError(
            "সার্ভারে GEMINI_API_KEY বসানো হয়নি। Google AI Studio থেকে ফ্রি "
            "চাবি নিয়ে সার্ভারের Environment-এ GEMINI_API_KEY বসান।"
        )
    body = json.dumps({
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_text}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": max_tokens},
    }).encode()
    global _active_model
    candidates = ([_active_model] if _active_model else []) + \
        [m for m in MODELS if m != _active_model]
    errors = []
    for round_no in range(rounds):
        for model in candidates:
            url = ("https://generativelanguage.googleapis.com/v1beta/"
                   f"models/{model}:generateContent")
            req = urllib.request.Request(url, data=body, headers={
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_KEY,
            })
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read())
            except urllib.error.HTTPError as e:
                if e.code in (400, 403, 404, 429, 500, 502, 503):
                    errors.append(
                        f"{model} HTTP {e.code}: "
                        + e.read().decode("utf-8", "ignore")[:160])
                    continue
                raise
            except (TimeoutError, urllib.error.URLError) as e:
                errors.append(f"{model}: {e}")
                continue
            _active_model = model
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        if round_no < rounds - 1:
            time.sleep(2 * (round_no + 1))
    raise RuntimeError(
        "কোনো Gemini মডেলই চলল না — " + " | ".join(errors))


def run_agent(agent_id: str, task: str) -> str:
    """Runs one expert agent with its own system prompt from agents.json."""
    agent = AGENTS[agent_id]
    return gemini(
        agent["system_prompt"]
        + "\n\nReply in Bangla (বাংলা অক্ষর), short and structured with "
          "bullet points. Never copy the reference channel's words; "
          "learn the style only.",
        task,
    )


# ---------------------------------------------------------------------------
# YouTube public data: Data API if key set, else RSS / yt-dlp fallback.
# ---------------------------------------------------------------------------
def normalize_youtube_url(raw: str) -> str | None:
    """Canonical channel URL from any pasted shape, or None if hopeless.

    Accepts https/http or no scheme, www/m/music hosts, @handle alone,
    bare handle, /channel/UC..., /c/name, /user/name, trailing params
    or slashes, uppercase hosts, and links embedded in share text.
    Mirrors lib/youtube_link.dart in the app so both sides agree.
    """
    text = (raw or "").strip()
    if not text:
        return None
    embedded = re.search(
        r"(?:https?://)?(?:www\.|m\.|music\.)?"
        r"(?:youtube\.com|youtu\.be)/[^\s]+", text, re.I)
    if embedded:
        text = embedded.group(0)
    else:
        text = text.split()[0]
    text = re.sub(r"[)\].,;!?]+$", "", text)
    m = re.fullmatch(r"@([A-Za-z0-9._-]{3,30})", text)
    if m:
        return f"https://www.youtube.com/@{m.group(1)}"
    if re.fullmatch(r"[A-Za-z0-9._-]{3,30}", text) \
            and ".com" not in text.lower():
        return f"https://www.youtube.com/@{text}"
    url = text if re.match(r"https?://", text, re.I) else f"https://{text}"
    parts = urllib.parse.urlparse(url)
    host = (parts.hostname or "").lower()
    if not (host == "youtube.com" or host.endswith(".youtube.com")
            or host == "youtu.be" or host.endswith(".youtu.be")):
        return None
    segments = [urllib.parse.unquote(s)
                for s in parts.path.split("/") if s]
    if not segments:
        return None
    first = segments[0]
    if first.startswith("@") and len(first) > 1:
        return f"https://www.youtube.com/{first}"
    if first in ("channel", "c", "user") and len(segments) >= 2:
        return f"https://www.youtube.com/{first}/{segments[1]}"
    if len(segments) == 1 and "." not in first:
        return f"https://www.youtube.com/@{first}"
    return f"https://www.youtube.com{parts.path}"


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read())


def _channel_id_from_url(url: str) -> str:
    """Finds UC... channel id from a URL, fetching the page if needed."""
    m = re.search(r"(UC[0-9A-Za-z_-]{22})", url)
    if m:
        return m.group(1)
    # Handle / custom URL: read the public page and look for channelId.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", "ignore")
    m = (re.search(r'"externalId":"(UC[0-9A-Za-z_-]{22})"', html)
         or re.search(r'"browseId":"(UC[0-9A-Za-z_-]{22})"', html)
         or re.search(r'channel_id=(UC[0-9A-Za-z_-]{22})', html))
    if not m:
        raise ValueError("চ্যানেলের আইডি পাওয়া যায়নি — লিংকটা ঠিক আছে কি দেখুন")
    return m.group(1)


def fetch_channel(url: str) -> dict:
    """Returns {channel, videos:[{title,url,published,views?}], source}."""
    if YOUTUBE_KEY:
        return _fetch_via_api(url)
    return _fetch_via_rss(url)


def _fetch_via_api(url: str) -> dict:
    handle = re.search(r"youtube\.com/@([\w.-]+)", url)
    if handle:
        q = f"forHandle=@{handle.group(1)}"
    else:
        q = f"id={_channel_id_from_url(url)}"
    data = _get_json(
        "https://www.googleapis.com/youtube/v3/channels"
        f"?part=snippet,statistics,contentDetails&{q}&key={YOUTUBE_KEY}")
    items = data.get("items") or []
    if not items:
        raise ValueError("চ্যানেল পাওয়া যায়নি — লিংকটা ঠিক আছে কি দেখুন")
    ch = items[0]
    uploads = ch["contentDetails"]["relatedPlaylists"]["uploads"]
    pl = _get_json(
        "https://www.googleapis.com/youtube/v3/playlistItems"
        f"?part=snippet&maxResults=15&playlistId={uploads}&key={YOUTUBE_KEY}")
    videos = [{
        "title": i["snippet"]["title"],
        "url": "https://youtu.be/" + i["snippet"]["resourceId"]["videoId"],
        "published": i["snippet"].get("publishedAt", ""),
        "description": i["snippet"].get("description", "")[:300],
    } for i in pl.get("items", [])]
    return {
        "source": "youtube-data-api",
        "channel": {
            "title": ch["snippet"]["title"],
            "description": ch["snippet"].get("description", "")[:500],
            "subscribers": ch["statistics"].get("subscriberCount", ""),
            "video_count": ch["statistics"].get("videoCount", ""),
            "url": url,
        },
        "videos": videos,
    }


def _fetch_via_page(url: str) -> dict:
    """No-key fallback: scrape public /videos page titles (RSS can 503)."""
    base = url.rstrip("/")
    if "/videos" not in base and "/channel/" not in base:
        base += "/videos"
    req = urllib.request.Request(base, headers={
        "User-Agent": "Mozilla/5.0", "Accept-Language": "bn"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", "ignore")
    titles = re.findall(
        r'"lockupMetadataViewModel":\{"title":\{"content":"([^"]+)"', html)
    ids = re.findall(r'"contentId":"([\w-]{11})"', html)
    name = re.search(r'<meta property="og:title" content="([^"]+)"', html)
    videos = []
    seen = set()
    for vid, title in zip(ids, titles):
        if vid in seen:
            continue
        seen.add(vid)
        videos.append({"title": title, "url": f"https://youtu.be/{vid}",
                       "published": "", "description": ""})
        if len(videos) >= 15:
            break
    return {"source": "public-page-fallback",
            "channel": {"title": name.group(1) if name else "", "url": url},
            "videos": videos}


def _fetch_via_rss(url: str) -> dict:
    """No-key fallback: public RSS feed, then public page, then yt-dlp."""
    try:
        return _rss(url)
    except Exception:
        pass
    try:
        data = _fetch_via_page(url)
        if data["videos"]:
            return data
    except Exception:
        pass
    # YouTube sometimes 503s datacenter IPs, and a brand-new channel may
    # have no videos yet. Never fail the whole analysis for that: agents
    # can still work from the channel URL/handle alone.
    handle = re.search(r"youtube\.com/@([\w.-]+)", url)
    return {"source": "url-only-fallback",
            "channel": {"title": handle.group(1) if handle else "",
                        "url": url},
            "videos": []}


def _rss(url: str) -> dict:
    channel_id = _channel_id_from_url(url)
    feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    req = urllib.request.Request(feed_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ET.fromstring(resp.read())
    ns = {"a": "http://www.w3.org/2005/Atom",
          "yt": "http://www.youtube.com/xml/schemas/2015",
          "media": "http://search.yahoo.com/mrss/"}
    title_el = root.find("a:title", ns)
    videos = []
    for entry in root.findall("a:entry", ns)[:15]:
        vid = entry.findtext("yt:videoId", "", ns)
        videos.append({
            "title": entry.findtext("a:title", "", ns),
            "url": f"https://youtu.be/{vid}",
            "published": entry.findtext("a:published", "", ns),
            "description": entry.findtext(
                "media:group/media:description", "", ns)[:300],
        })
    if not videos:
        videos = _fetch_via_ytdlp(url)
    return {
        "source": "rss-fallback",
        "channel": {"title": title_el.text if title_el is not None else "",
                    "url": url, "channel_id": channel_id},
        "videos": videos,
    }


def _fetch_via_ytdlp(url: str) -> list:
    """Last-resort fallback when yt-dlp happens to be installed."""
    try:
        out = subprocess.run(
            ["yt-dlp", "--flat-playlist", "--playlist-end", "15",
             "-J", url],
            capture_output=True, text=True, timeout=90)
        data = json.loads(out.stdout)
        return [{"title": e.get("title", ""), "url": e.get("url", ""),
                 "published": "", "description": ""}
                for e in data.get("entries", [])]
    except Exception:
        return []


def channel_brief(data: dict) -> str:
    """Compact text brief handed to every analysis agent."""
    lines = [f"চ্যানেল: {data['channel'].get('title','')} ({data['channel'].get('url','')})"]
    if data["channel"].get("subscribers"):
        lines.append(f"সাবস্ক্রাইবার: {data['channel']['subscribers']}, "
                     f"ভিডিও: {data['channel'].get('video_count','')}")
    if data["channel"].get("description"):
        lines.append(f"চ্যানেল বর্ণনা: {data['channel']['description']}")
    lines.append("\nসাম্প্রতিক ভিডিও:")
    for i, v in enumerate(data["videos"], 1):
        lines.append(f"{i}. {v['title']} | {v['published'][:10]} | {v['url']}")
        if v.get("description"):
            lines.append(f"   বর্ণনা: {v['description'][:160]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
def analyze(url: str) -> dict:
    """Director assigns, 9 analysis agents report, Quality reviews."""
    data = fetch_channel(url)
    brief = channel_brief(data)
    director_note = run_agent(
        "director",
        f"এই চ্যানেলের লিংক এসেছে। টিমকে কী কী দেখতে বলবেন, সংক্ষেপে লিখুন।\n\n{brief}")
    reports = {}
    for agent_id in ANALYSIS_TEAM:
        agent = AGENTS[agent_id]
        reports[agent_id] = {
            "agent": agent["name_bn"],
            "report": run_agent(
                agent_id,
                f"আপনার কাজ: {agent['role']}\n"
                f"নিচের চ্যানেলের তথ্য থেকে শুধু আপনার বিষয়ে অ্যানালাইসিস করুন: "
                f"কী কাজ করছে, প্যাটার্ন কী, আমরা নিজের চ্যানেলে কীভাবে "
                f"একই স্টাইলে (কপি না করে) ব্যবহার করব।\n\n{brief}"),
        }
    joined = "\n\n".join(
        f"## {r['agent']}\n{r['report']}" for r in reports.values())
    quality = run_agent(
        "quality",
        "নিচের ৯টা অ্যানালাইসিস রিপোর্ট যাচাই করুন। প্রতিটিকে ১০-এ স্কোর "
        "দিন, ভুল/দুর্বলতা ধরিয়ে দিন, শেষে OK নাকি ফেরত তা বলুন।\n\n" + joined)
    summary = run_agent(
        "director",
        "কোয়ালিটি যাচাইসহ পুরো অ্যানালাইসিসের সারসংক্ষেপ সজীবের জন্য "
        "সহজ বাংলায় লিখুন: এই চ্যানেলের স্টাইল কী, আমরা কী শিখলাম, "
        "পরের ধাপ স্যাম্পল ভিডিওতে কী থাকবে।\n\n"
        f"রিপোর্ট:\n{joined}\n\nকোয়ালিটি:\n{quality}")
    return {
        "ok": True,
        "channel": data["channel"],
        "videos": data["videos"],
        "source": data["source"],
        "director_note": director_note,
        "reports": reports,
        "quality_review": quality,
        "summary_bn": summary,
    }


def sample(payload: dict) -> dict:
    """Sample Man team builds a full sample package, Quality checks it."""
    context = (payload.get("analysis_report") or "").strip()
    topic = (payload.get("topic") or "").strip()
    base = ("অ্যানালাইসিস রিপোর্ট অনুযায়ী একই স্টাইলে কিন্তু সম্পূর্ণ "
            "নিজস্ব টপিক ও কথায় স্যাম্পল ভিডিও প্যাকেজ বানান।")
    if topic:
        base += f"\nসজীবের পছন্দের টপিক: {topic}"
    if context:
        base += f"\n\nঅ্যানালাইসিস:\n{context[:6000]}"
    package = {}
    done = ""
    for agent_id, what, key in SAMPLE_STEPS:
        package[key] = run_agent(
            agent_id,
            f"{base}\n\nআগের ধাপে যা তৈরি হয়েছে:\n{done[:4000]}\n\n"
            f"এখন আপনার কাজ: {what}। শুধু আপনার অংশটাই লিখুন।")
        done += f"\n\n[{key}]\n{package[key]}"
    quality = run_agent(
        "quality",
        "স্যাম্পল প্যাকেজ যাচাই করুন: হুক, থাম্বনেইল, টাইটেল, ট্যাগ, "
        "ডেসক্রিপশন — প্রতিটি ১০-এ স্কোর, ৮-এর নিচে হলে ভুল ধরিয়ে "
        "দিন, শেষে OK/ফেরত বলুন।\n\n" + done[:8000])
    return {"ok": True, "package": package, "quality_review": quality,
            "sample_man_note": run_agent(
                "sample_man",
                "স্যাম্পল প্যাকেজ তৈরি। সজীবের জন্য ৩-৪ লাইনে বলুন "
                "ভিডিওটা কেমন হবে।\n\n" + done[:4000])}



def chat(payload: dict) -> dict:
    """Sajib AI online chat: one Gemini reply in the user's language.

    History is a short list of {role, text} turns from the phone; only the
    last 12 turns are sent so a long chat cannot blow up the request.
    """
    message = (payload.get("message") or "").strip()
    if not message:
        return {"ok": False, "error": "বার্তা লিখুন"}
    history = payload.get("history") or []
    lines = []
    for turn in history[-6:]:
        if isinstance(turn, dict) and turn.get("text"):
            who = "সজীব" if turn.get("role") == "user" else "Sajib AI"
            lines.append(f"{who}: {str(turn['text'])[:600]}")
    context = "\n".join(lines)
    prompt = (f"আগের কথোপকথন:\n{context}\n\n" if context else "") + \
        f"সজীবের নতুন বার্তা: {message[:3000]}"
    extra_system = str(payload.get("system") or "")[:1500]
    reply = gemini(
        (extra_system + "\n" if extra_system else "") +
        "তুমি Sajib AI, সজীবের নিজের AI সহকারী। ব্যবহারকারী যে ভাষায় "
        "লিখবে সেই ভাষায় উত্তর দাও (বাংলা লিখলে বাংলা অক্ষরে)। সহজ, "
        "বন্ধুসুলভ, কাজের উত্তর দাও; অযথা লম্বা করো না। গুরুত্বপূর্ণ: "
        "এই অ্যাপ কোড লিখতে (HTML প্রিভিউসহ), ছবি ও থাম্বনেইল "
        "বানাতে, আপলোড করা ছবি এডিট করতে, GIF অ্যানিমেশন আর "
        "ভয়েস/মিউজিক বানাতে পারে — কখনো বলবে না যে তুমি এসব "
        "পারো না বা "
        "অন্য অ্যাপে যেতে হবে। ছবির অনুরোধ এলে শুধু বলো ছবিটা "
        "বানিয়ে দিচ্ছি।",
        prompt, max_tokens=900, timeout=25, rounds=2)
    return {"ok": True, "reply": reply}


IMAGE_MODELS = ("gemini-2.5-flash-image",
                "gemini-3.1-flash-image-preview",
                "gemini-2.0-flash-preview-image-generation")


def _gemini_image(parts: list) -> tuple:
    """Call Gemini image models with text (+ optional inline image) parts.

    Returns (base64, mime, model) or (None, None, error-summary). This is
    the one shared path for generation, thumbnails and uploaded-image
    editing, so every visual feature behaves the same way.
    """
    errors = []
    if not GEMINI_KEY or MOCK:
        return None, None, "no gemini key"
    for model in IMAGE_MODELS:
        body = json.dumps({
            "contents": [{"parts": parts}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        }).encode()
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/"
            f"models/{model}:generateContent", data=body, headers={
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_KEY})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            for part in data["candidates"][0]["content"]["parts"]:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    return (inline["data"],
                            inline.get("mimeType", "image/png"), model)
            errors.append(f"{model}: no image part")
        except Exception as e:  # try the next model name
            errors.append(f"{model}: {e}")
    return None, None, " | ".join(errors)[:300]


def _visual_plan(prompt: str, mode: str) -> tuple:
    """Turn any-language request into (English image prompt, overlay text).

    For thumbnails the overlay text is a separate 2-4 word Bangla
    curiosity phrase: AI image models mangle Bangla letters, so the base
    image is generated text-free and the phone app draws the Bangla text
    itself with correct shaping.
    """
    quoted = re.search(r"[\"“'‘]([^\"”'’]{2,60})[\"”'’]", prompt)
    overlay = quoted.group(1).strip() if quoted else ""
    labelled = re.search(
        r"(?:লেখা|টেক্সট|text|title|শিরোনাম)\s*[:：-]\s*(.+)$",
        prompt, re.IGNORECASE)
    if labelled:
        overlay = labelled.group(1).strip().strip("\"'“”")[:60]
    try:
        raw = gemini(
            "You plan images for a creator app. Reply with JSON only: "
            '{"prompt_en": "...", "overlay_text": "..."}. prompt_en is '
            "one detailed English image-generation prompt: cinematic, "
            "colourful, dramatic light, one huge clear subject, high "
            "contrast, professional, absolutely no text, no letters, no "
            "watermark, no logo in the image. For a YouTube thumbnail, "
            "compose for a wide 16:9 frame, subject large on one side, "
            "clean darker space on the other side for big text. "
            "overlay_text: only for thumbnails/posters — the exact text "
            "the user asked to write, or if none was given invent a "
            "2-4 word Bangla curiosity/shock phrase (Bangla script, not "
            "repeating a title). For plain images overlay_text is \"\".",
            f"mode={mode}\nrequest: {prompt[:1000]}")
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        plan = json.loads(m.group(0)) if m else {}
        en = str(plan.get("prompt_en") or "").strip()
        if not overlay:
            overlay = str(plan.get("overlay_text") or "").strip()[:60]
        if en:
            return en, overlay
    except Exception:
        pass
    return prompt, overlay


def image(payload: dict) -> dict:
    """Generate one image or thumbnail. Returns base64 + overlay text.

    Primary: Gemini image model on the existing free-tier key.
    Fallback: Pollinations free image API (no key). Thumbnails are
    1280x720 (1080x1920 for Shorts/Reels), plain images 1024x1024.
    """
    if payload.get("image_base64"):
        return edit_image(payload)
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "কী ছবি বানাব লিখুন"}
    mode = (payload.get("mode") or "image").strip().lower()
    low = prompt.lower()
    if mode not in ("image", "thumbnail", "poster"):
        mode = "image"
    if any(w in low for w in ("thumbnail", "থাম্বনেইল", "thummeil",
                              "thumbnel")):
        mode = "thumbnail"
    vertical = any(w in low for w in ("shorts", "reels", "শর্টস",
                                      "রিলস", "9:16", "vertical"))
    if mode in ("thumbnail", "poster"):
        width, height = (1080, 1920) if vertical else (1280, 720)
    else:
        width, height = (1080, 1920) if vertical else (1024, 1024)
    en, overlay = _visual_plan(prompt, mode)
    b64, mime, model_or_err = _gemini_image([{"text": en}])
    if b64:
        return {"ok": True, "image_base64": b64, "mime": mime,
                "prompt_en": en, "model": model_or_err, "mode": mode,
                "overlay_text": overlay, "width": width, "height": height}
    errors = [model_or_err]
    # Free no-key fallback, at the exact size the feature needs.
    import base64 as _b64
    url = ("https://image.pollinations.ai/prompt/"
           + urllib.parse.quote(en[:500])
           + f"?width={width}&height={height}&nologo=true&seed="
           + str(int(time.time()) % 100000))
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "SajibAI/1.2"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read()
            if len(raw) > 5000:
                return {"ok": True,
                        "image_base64": _b64.b64encode(raw).decode(),
                        "mime": "image/jpeg", "prompt_en": en,
                        "model": "pollinations-free", "mode": mode,
                        "overlay_text": overlay,
                        "width": width, "height": height}
            errors.append("pollinations: tiny response")
        except Exception as e:
            errors.append(f"pollinations: {e}")
            time.sleep(8)
    return {"ok": False, "error": "ছবি বানানো যায়নি, আবার চেষ্টা করুন। "
            + " | ".join(errors)[:300]}


def edit_image(payload: dict) -> dict:
    """AI-edit an uploaded image: background, style, objects, enhance.

    The phone sends the photo as base64; Gemini's image model returns
    the edited picture. Identity, face and composition are preserved
    unless the user explicitly asks to change them.
    """
    prompt = (payload.get("prompt") or "").strip() or \
        "Enhance this image professionally: sharper, richer colour, " \
        "better light, clean background."
    b64_in = (payload.get("image_base64") or "").strip()
    mime_in = (payload.get("mime") or "image/jpeg").strip()
    if not b64_in:
        return {"ok": False, "error": "আগে একটা ছবি দিন, তারপর এডিট বলুন।"}
    if len(b64_in) > 12_000_000:  # ~9 MB photo ceiling
        return {"ok": False,
                "error": "ছবিটা অনেক বড়। ছোট ছবি দিয়ে আবার চেষ্টা করুন।"}
    try:
        instruction = gemini(
            "Turn the user's image-edit request (any language) into one "
            "clear English editing instruction for an image model. "
            "Preserve the person's face, identity and the composition "
            "unless the user asks to change them. Professional, "
            "photorealistic result, no watermark, no added text unless "
            "asked. Reply with the instruction only.",
            prompt[:1000])
    except Exception:
        instruction = prompt
    b64, mime, model_or_err = _gemini_image([
        {"text": instruction},
        {"inlineData": {"mimeType": mime_in, "data": b64_in}},
    ])
    if b64:
        return {"ok": True, "image_base64": b64, "mime": mime,
                "prompt_en": instruction, "model": model_or_err,
                "mode": "edit", "overlay_text": ""}
    return {"ok": False,
            "error": "এই ছবিটা এডিট করা যায়নি, আবার চেষ্টা করুন। "
                     + str(model_or_err)[:200]}


def code_gen(payload: dict) -> dict:
    """Claude-style code generation for Sajib AI.

    App/website/game/tool requests become ONE self-contained HTML file
    (inline CSS+JS, no external files) so the phone app can preview it
    instantly in a WebView. A named language (Flutter, Python, ...)
    is honoured as-is. Returns title/language/filename/code plus a
    short Bangla explanation of how to use it.
    """
    prompt = (payload.get("prompt") or payload.get("message") or "").strip()
    if not prompt:
        return {"ok": False, "error": "কী কোড বানাব লিখুন"}
    raw = gemini(
        "You are the coding engine of Sajib AI, like Claude. The user "
        "writes Bangla or Roman Bangla. Reply with JSON ONLY, no "
        "markdown fence: {\"title\": \"...\", \"language\": \"html\", "
        "\"filename\": \"app.html\", \"code\": \"...\", "
        "\"explanation\": \"...\"}. Rules: if the user asks for an "
        "app, website, game, calculator, tool or page and names no "
        "language, write ONE complete self-contained HTML file with "
        "inline CSS and JavaScript (no external links, works offline, "
        "mobile-first, beautiful modern design, Bangla UI text when "
        "the request is Bangla). If a language is named (Flutter/Dart, "
        "Python, JavaScript, PHP...), write clean complete runnable "
        "code in that language with English comments. Code must be "
        "complete, never truncated, no placeholders. explanation: "
        "2-4 short Bangla sentences: what it does and how to use it.",
        prompt[:3000], max_tokens=8192)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            code = str(data.get("code") or "").strip()
            if code:
                lang = str(data.get("language") or "html").strip().lower()
                ext = {"html": "html", "dart": "dart", "flutter": "dart",
                       "python": "py", "javascript": "js", "js": "js",
                       "php": "php", "css": "css"}.get(lang, "txt")
                return {"ok": True,
                        "title": str(data.get("title") or "Sajib AI Code")[:80],
                        "language": lang,
                        "filename": str(data.get("filename")
                                        or f"sajib-ai-code.{ext}")[:60],
                        "code": code,
                        "explanation": str(data.get("explanation") or "")[:600]}
        except Exception:
            pass
    # Fallback: the model answered with a fenced block instead of JSON.
    fence = re.search(r"```(\w*)\n(.*?)```", raw, re.DOTALL)
    if fence:
        lang = (fence.group(1) or "html").lower()
        return {"ok": True, "title": "Sajib AI Code", "language": lang,
                "filename": "sajib-ai-code." +
                {"html": "html", "dart": "dart", "python": "py"}.get(lang, "txt"),
                "code": fence.group(2).strip(), "explanation": ""}
    return {"ok": False, "error": "কোড বানানো যায়নি, আবার চেষ্টা করুন।"}


def _wav_wrap(pcm: bytes, rate: int = 24000) -> bytes:
    """Wrap raw s16le mono PCM (Gemini TTS output) in a WAV header."""
    import struct
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) +
            b"data" + struct.pack("<I", len(pcm)) + pcm)


def tts(payload: dict) -> dict:
    """Voice generation: Gemini TTS first, free Translate TTS fallback.

    Returns base64 audio (WAV from Gemini, MP3 from the fallback) so
    the app can play and share it. Bangla text uses a Bangla voice.
    """
    import base64 as _b64
    text = (payload.get("text") or payload.get("prompt") or "").strip()
    if not text:
        return {"ok": False, "error": "কী বলব লিখুন"}
    text = text[:1200]
    voice = (payload.get("voice") or "Kore").strip()
    if voice not in ("Kore", "Puck", "Charon", "Fenrir", "Aoede", "Leda"):
        voice = "Kore"
    # v3.3.0 Voice catalog: a chosen voice/style must really be
    # used, so skip the one-voice fast path and let Gemini TTS
    # speak in that voice/style (gtts stays as fallback).
    style = (payload.get("style") or "").strip()[:160]
    chosen_voice = bool(payload.get("voice") or style)
    errors = []
    # Fast free voice FIRST: Gemini TTS returns a huge WAV whose
    # base64 JSON was truncated in transit (IncompleteRead in the
    # app, so audio never arrived). Translate TTS MP3 is ~10x
    # smaller and arrives reliably; Gemini stays as fallback.
    _lang = "bn" if re.search(r"[\u0980-\u09FF]", text) else "en"
    if len(text) <= 190 and not chosen_voice:
        try:
            _url = ("https://translate.google.com/translate_tts?ie=UTF-8"
                    f"&tl={_lang}&client=tw-ob&q=" +
                    urllib.parse.quote(text))
            _req = urllib.request.Request(
                _url, headers={"User-Agent": "Mozilla/5.0 SajibAI/2.3"})
            with urllib.request.urlopen(_req, timeout=25) as _resp:
                _audio = _resp.read()
            if len(_audio) > 2000:
                return {"ok": True,
                        "audio_base64": _b64.b64encode(_audio).decode(),
                        "mime": "audio/mpeg", "ext": "mp3",
                        "model": "gtts-fast"}
        except Exception as e:
            errors.append(f"gtts-fast: {e}")
    if GEMINI_KEY and not MOCK:
        # One fast model only: trying two slow TTS models in series
        # blew past the app timeout, so audio never arrived.
        for model in ("gemini-2.5-flash-preview-tts",):
            body = json.dumps({
                "contents": [{"parts": [{"text":
                    "Read aloud naturally like a real human, warm and clear" + (f", in this style: {style}" if style else "") + ": " + text}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig":
                                     {"voiceName": voice}}}},
            }).encode()
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/"
                f"models/{model}:generateContent", data=body, headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": GEMINI_KEY})
            try:
                with urllib.request.urlopen(req, timeout=35) as resp:
                    data = json.loads(resp.read())
                for part in data["candidates"][0]["content"]["parts"]:
                    inline = part.get("inlineData") or part.get("inline_data")
                    if inline and inline.get("data"):
                        pcm = _b64.b64decode(inline["data"])
                        return {"ok": True,
                                "audio_base64":
                                    _b64.b64encode(_wav_wrap(pcm)).decode(),
                                "mime": "audio/wav", "ext": "wav",
                                "model": model}
                errors.append(f"{model}: no audio part")
            except Exception as e:
                errors.append(f"{model}: {e}")
    # Free no-key fallback: Google Translate TTS, chunked at sentence
    # boundaries (its per-request limit is about 200 characters).
    lang = "bn" if re.search(r"[\u0980-\u09FF]", text) else "en"
    chunks, cur = [], ""
    for piece in re.split(r"(?<=[।.!?])\s+", text):
        while len(piece) > 180:
            chunks.append(piece[:180]); piece = piece[180:]
        if len(cur) + len(piece) > 180:
            chunks.append(cur); cur = piece
        else:
            cur = (cur + " " + piece).strip()
    if cur:
        chunks.append(cur)
    audio = b""
    for chunk in chunks[:10]:
        url = ("https://translate.google.com/translate_tts?ie=UTF-8"
               f"&tl={lang}&client=tw-ob&q=" + urllib.parse.quote(chunk))
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 SajibAI/2.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                audio += resp.read()
        except Exception as e:
            errors.append(f"gtts: {e}")
            break
    if len(audio) > 2000:
        return {"ok": True, "audio_base64": _b64.b64encode(audio).decode(),
                "mime": "audio/mpeg", "ext": "mp3", "model": "gtts-free"}
    return {"ok": False, "error": "ভয়েস বানানো যায়নি, আবার চেষ্টা করুন। "
            + " | ".join(errors)[:250]}



# ---------------------------------------------------------------------------
# Public Skills/Projects store (v3.2.0): users may publish a skill or
# project as Public so other Sajib AI users can search and import it.
# Default is Private (nothing leaves the phone). Storage is a free
# persistent KV document (kvdb.io bucket, overridable by env); the
# backend sanitizes every item on write AND on read, caps sizes,
# strips anything that looks like a secret, and only an owner key
# (returned once at publish, stored as a hash) can unpublish.
# ---------------------------------------------------------------------------
import hashlib
import secrets as _secrets
import urllib.parse

PUBLIC_KV_BUCKET = os.environ.get(
    "PUBLIC_KV_BUCKET", "VmYW43wHP71EPU75B6eUAG").strip()
PUBLIC_KV_KEY = "sajib-ai-public-v1"
_SECRET_RE = re.compile(
    r"(api[_-]?key|password|passwd|secret|token|bearer|AIza[0-9A-Za-z_-]{10,}|"
    r"sk-[0-9A-Za-z]{10,}|ghp_[0-9A-Za-z]{10,})", re.I)


_public_cache: list = []


def _public_load() -> list:
    """Read + sanitize the public items document (retry + cache:
    the free KV read is occasionally flaky, never lose the list)."""
    global _public_cache
    for _try in range(3):
        try:
            url = f"https://kvdb.io/{PUBLIC_KV_BUCKET}/{PUBLIC_KV_KEY}"
            with urllib.request.urlopen(url, timeout=15) as resp:
                data = json.loads(resp.read() or b"{}")
            items = data.get("items") if isinstance(data, dict) else []
            clean = []
            for it in items or []:
                v = _public_sanitize(it, keep_meta=True)
                if v:
                    clean.append(v)
            if clean or not _public_cache:
                _public_cache = clean[:500]
                return _public_cache
        except Exception:
            pass
        time.sleep(0.6)
    return _public_cache


def _public_save(items: list) -> bool:
    global _public_cache
    for _try in range(3):
        try:
            body = json.dumps({"items": items[:500]},
                              ensure_ascii=False).encode()
            req = urllib.request.Request(
                f"https://kvdb.io/{PUBLIC_KV_BUCKET}/{PUBLIC_KV_KEY}",
                data=body, method="PUT",
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    _public_cache = items[:500]
                    return True
        except Exception:
            pass
        time.sleep(0.6)
    return False


def _public_sanitize(it, keep_meta: bool = False):
    """Validate one public item; None when unusable or secret-like."""
    if not isinstance(it, dict):
        return None
    typ = str(it.get("type") or "").strip()
    if typ not in ("skill", "project"):
        return None
    name = str(it.get("name") or "").strip()[:80]
    instructions = str(it.get("instructions") or "").strip()[:4000]
    if len(name) < 2 or len(instructions) < 5:
        return None
    description = str(it.get("description") or "").strip()[:300]
    author = str(it.get("author") or "Sajib AI user").strip()[:40]
    notes = [str(n).strip()[:1000] for n in (it.get("notes") or [])
             if str(n).strip()][:10]
    blob = name + description + instructions + " ".join(notes)
    if _SECRET_RE.search(blob):
        return None  # never publish anything secret-looking
    out = {"type": typ, "name": name, "description": description,
           "instructions": instructions, "notes": notes,
           "author": author}
    if keep_meta:
        out["id"] = str(it.get("id") or "")[:40]
        out["owner_hash"] = str(it.get("owner_hash") or "")[:80]
        out["created"] = str(it.get("created") or "")[:40]
        if not out["id"]:
            return None
    return out


def _public_view(it: dict) -> dict:
    """Public-facing item (owner hash never leaves the server)."""
    return {k: it.get(k, "") for k in
            ("id", "type", "name", "description", "instructions",
             "notes", "author", "created")}


def public_list(payload: dict) -> dict:
    typ = str(payload.get("type") or "").strip()
    q = str(payload.get("q") or "").strip().lower()
    items = _public_load()
    if typ in ("skill", "project"):
        items = [i for i in items if i["type"] == typ]
    if q:
        items = [i for i in items if q in (
            i["name"] + " " + i["description"] + " " +
            i["instructions"] + " " + i["author"]).lower()]
    return {"ok": True, "items": [_public_view(i) for i in items[:100]]}


def public_publish(payload: dict) -> dict:
    item = _public_sanitize(payload)
    if not item:
        return {"ok": False,
                "error": "নাম/নির্দেশনা ঠিকমতো দিন; পাসওয়ার্ড/API key জাতীয় কিছু পাবলিক করা যাবে না"}
    items = _public_load()
    owner_key = _secrets.token_urlsafe(18)
    item["id"] = hashlib.sha256(
        (item["type"] + item["name"] + item["author"] +
         owner_key).encode()).hexdigest()[:20]
    item["owner_hash"] = hashlib.sha256(owner_key.encode()).hexdigest()
    item["created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    # Re-publishing the same name by the same author replaces it.
    items = [i for i in items if not (
        i["type"] == item["type"] and i["name"] == item["name"]
        and i["author"] == item["author"])]
    items.insert(0, item)
    if not _public_save(items):
        return {"ok": False, "error": "পাবলিক স্টোরে সেভ হয়নি, আবার চেষ্টা করুন"}
    return {"ok": True, "item": _public_view(item),
            "owner_key": owner_key}


def public_unpublish(payload: dict) -> dict:
    item_id = str(payload.get("id") or "")
    owner_key = str(payload.get("owner_key") or "")
    items = _public_load()
    target = next((i for i in items if i["id"] == item_id), None)
    if not target:
        return {"ok": True, "removed": False}
    if hashlib.sha256(owner_key.encode()).hexdigest() != \
            target.get("owner_hash"):
        return {"ok": False, "error": "শুধু মালিকই পাবলিক থেকে সরাতে পারবেন"}
    items = [i for i in items if i["id"] != item_id]
    if not _public_save(items):
        return {"ok": False, "error": "সরানো যায়নি, আবার চেষ্টা করুন"}
    return {"ok": True, "removed": True}


# ---------------------------------------------------------------------------
# HTTP server (stdlib only)
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        # Explicit length: without it large base64 audio/image replies
        # were truncated in transit (IncompleteRead in the app).
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        for _i in range(0, len(body), 16384):
            self.wfile.write(body[_i:_i + 16384])
            self.wfile.flush()

    def do_OPTIONS(self):
        self._send(200, {"ok": True})

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path.rstrip("/")
        query = {k: v[0] for k, v in
                 urllib.parse.parse_qs(parsed.query).items()}
        if route in ("/public/list", "/public/search"):
            return self._send(200, public_list(query))
        if route == "/public/get":
            items = _public_load()
            found = next((i for i in items
                          if i["id"] == query.get("id", "")), None)
            if not found:
                return self._send(404, {"ok": False, "error": "পাওয়া যায়নি"})
            return self._send(200, {"ok": True, "item": _public_view(found)})
        if route in ("", "/health"):
            self._send(200, {
                "ok": True, "service": "content-agent-backend",
                "model": MODEL, "fallback_models": MODELS,
                "active_model": _active_model, "mock": MOCK,
                "gemini_key_set": bool(GEMINI_KEY),
                "youtube_key_set": bool(YOUTUBE_KEY),
                "agents": len(AGENTS),
            })
        else:
            self._send(404, {"ok": False, "error": "পাওয়া যায়নি"})

    def _read_body(self) -> bytes:
        """Read the request body, decoding chunked transfer encoding.

        Dart's HttpClient (Sajib AI app) sends chunked bodies when no
        Content-Length is set; BaseHTTPRequestHandler does not decode
        them, so the payload arrived empty and every /chat call failed
        with "বার্তা লিখুন". Decode the chunks manually.
        """
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            chunks = []
            while True:
                size_line = self.rfile.readline(65536).strip()
                try:
                    size = int(size_line.split(b";")[0], 16)
                except ValueError:
                    break
                if size == 0:
                    # Consume any trailer lines up to the blank line.
                    while self.rfile.readline(65536) not in (b"\r\n", b"\n", b""):
                        pass
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.readline(65536)  # CRLF after each chunk
            return b"".join(chunks)
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length)

    def do_POST(self):
        try:
            payload = json.loads(self._read_body() or b"{}")
        except Exception:
            return self._send(400, {"ok": False, "error": "ভুল ডেটা পাঠানো হয়েছে"})
        try:
            if self.path.rstrip("/") == "/analyze":
                url = normalize_youtube_url(
                    payload.get("youtube_channel_url") or "")
                if not url:
                    return self._send(400, {
                        "ok": False,
                        "error": "সঠিক YouTube চ্যানেলের লিংক দিন"})
                return self._send(200, analyze(url))
            if self.path.rstrip("/") == "/sample":
                return self._send(200, sample(payload))
            if self.path.rstrip("/") == "/image":
                result = image(payload)
                return self._send(200 if result.get("ok") else 502, result)
            if self.path.rstrip("/") in ("/image-edit", "/edit-image"):
                result = edit_image(payload)
                return self._send(200 if result.get("ok") else 502, result)
            if self.path.rstrip("/") == "/code":
                result = code_gen(payload)
                return self._send(200 if result.get("ok") else 502, result)
            if self.path.rstrip("/") in ("/tts", "/voice"):
                result = tts(payload)
                return self._send(200 if result.get("ok") else 502, result)
            if self.path.rstrip("/") == "/public/publish":
                result = public_publish(payload)
                return self._send(200 if result.get("ok") else 400, result)
            if self.path.rstrip("/") == "/public/unpublish":
                result = public_unpublish(payload)
                return self._send(200 if result.get("ok") else 400, result)
            if self.path.rstrip("/") in ("/public/list", "/public/search"):
                return self._send(200, public_list(payload))
            if self.path.rstrip("/") == "/chat":
                result = chat(payload)
                return self._send(200 if result.get("ok") else 400, result)
            return self._send(404, {"ok": False, "error": "পাওয়া যায়নি"})
        except NoKeyError as e:
            return self._send(503, {"ok": False, "error": str(e)})
        except Exception as e:  # graceful Bangla error, never a stack trace
            return self._send(502, {
                "ok": False,
                "error": f"কাজটা হয়নি: {e}. আবার চেষ্টা করুন।"})

    def log_message(self, *args):  # keep host logs clean
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"content-agent-backend on :{port} model={MODEL} mock={MOCK}")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
