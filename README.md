# Content AI Agent — ফ্রি ব্যাকএন্ড

এই সার্ভারটাই এজেন্টদের "মস্তিষ্ক"। অ্যাপ থেকে চ্যানেলের লিংক এলে
ডিরেক্টর + ৯ জন অ্যানালাইসিস এজেন্ট Gemini (ফ্রি টিয়ার) দিয়ে চ্যানেল
অ্যানালাইসিস করে, কোয়ালিটি এজেন্ট যাচাই করে, তারপর স্যাম্পল টিম
টপিক/স্ক্রিপ্ট/টাইটেল/ট্যাগ/ডেসক্রিপশন/থাম্বনেইল প্রম্পট বানায়।

খরচ: **০ টাকা** দিয়ে শুরু — Gemini ফ্রি টিয়ার + ফ্রি হোস্টিং।

## ১) ফ্রি Gemini চাবি নিন (২ মিনিট)

1. ফোনের ব্রাউজারে যান: https://aistudio.google.com/apikey
2. আপনার Gmail দিয়ে সাইন ইন করুন।
3. **Create API key** চাপুন, চাবিটা কপি করুন।
4. চাবি কাউকে পাঠাবেন না, চ্যাটেও নয় — শুধু সার্ভারের
   Environment সেটিংসে বসাবেন।

## ২) ফ্রি হোস্টিংয়ে তুলুন (Render, ফ্রি প্ল্যান)

1. https://render.com — Gmail দিয়ে অ্যাকাউন্ট খুলুন।
2. **New → Web Service** → এই `backend` ফোল্ডারটা GitHub রেপো থেকে
   যুক্ত করুন (অথবা পুরো প্রজেক্ট আপলোড করুন)।
3. সেটিংস: Build Command ফাঁকা/`true`, Start Command: `python3 app.py`
4. **Environment**-এ যোগ করুন:
   - `GEMINI_API_KEY` = আপনার ফ্রি চাবি
   - `GEMINI_MODEL` = `gemini-2.5-flash-lite`
   - (ঐচ্ছিক) `YOUTUBE_API_KEY` — না থাকলেও RSS দিয়ে চলবে
5. Deploy হলে একটা লিংক পাবেন, যেমন
   `https://content-agent-backend.onrender.com`
6. অ্যাপের হোম পেজে ⚙ সেটিংসে সেই লিংকটা বসিয়ে সেভ করুন। শেষ!

> ফ্রি প্ল্যানে সার্ভার ঘুমিয়ে থাকে — প্রথম কলটায় ৩০-৬০ সেকেন্ড
> বেশি লাগতে পারে, এটা স্বাভাবিক।

Railway দিয়েও হবে: New Project → Deploy from GitHub → একই
Environment ভেরিয়েবল বসান, Start Command `python3 app.py`।

## ৩) (ঐচ্ছিক) ফ্রি YouTube API চাবি

থাকলে চ্যানেলের সাবস্ক্রাইবার/ভিউসহ বেশি তথ্য পাওয়া যায়, না থাকলে
পাবলিক RSS ফিড দিয়ে সাম্প্রতিক ভিডিওর টাইটেল আসে।

1. https://console.cloud.google.com — প্রজেক্ট বানান
2. APIs & Services → **YouTube Data API v3** Enable করুন
3. Credentials → Create API key → Environment-এ `YOUTUBE_API_KEY`

## API

- `GET /health` — সার্ভার ঠিক আছে কি, চাবি বসানো আছে কি
- `POST /analyze` — `{"youtube_channel_url": "https://youtube.com/@..."}`
  → ডিরেক্টরের নোট, ৯ এজেন্টের রিপোর্ট, কোয়ালিটি রিভিউ, বাংলা সারসংক্ষেপ
- `POST /sample` — `{"analysis_report": "...", "topic": "..."}`
  → টপিক, স্ক্রিপ্ট, টাইটেল, থাম্বনেইল প্রম্পট, ট্যাগ, ডেসক্রিপশন,
  মিউজিক/SFX ও এডিট পরিকল্পনা + কোয়ালিটি রিভিউ

## নিজের কম্পিউটারে টেস্ট

```bash
MOCK=1 python3 app.py          # চাবি ছাড়া নমুনা উত্তর
GEMINI_API_KEY=... python3 app.py
curl localhost:8000/health
```

এজেন্টদের দক্ষ নির্দেশনা `agents.json`-এ, অ্যাপের `lib/agents.dart`
থেকে নেওয়া — দুই জায়গায় একই প্রম্পট।
