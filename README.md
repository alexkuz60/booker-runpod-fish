# booker-runpod-fish

Fish Speech 1.5 GPU worker для Booker (RunPod Serverless).
Альтернатива/комплимент к `booker-runpod-gpu` (OmniVoice).

## Контракт

Совместим с Booker Edge `synthesize-scene-runpod` v1. Полное описание payload и output —
в шапке `handler.py`. Аудио на выходе: **48 kHz / 16-bit mono WAV** (Booker Audio Standard).

## Деплой

1. Создать новый репозиторий `booker-runpod-fish` на GitHub, положить туда:
   - `Dockerfile`
   - `requirements.txt`
   - `handler.py`
   - `README.md`
2. В RunPod → New Serverless Endpoint → from GitHub:
   - Repo: `alexkuz60/booker-runpod-fish`
   - GPU: 24 GB (A5000/4090) для запаса, минимум 16 GB
   - Container Disk: 30 GB (модель ~5 GB + образ)
   - Max Workers: 1 для теста
3. Получить `Endpoint ID` → положить в Booker secrets как `RUNPOD_ENDPOINT_ID`
   (или сделать второй секрет `RUNPOD_FISH_ENDPOINT_ID` и переключаться вручную).
4. `RUNPOD_API_KEY` уже настроен в Booker — переиспользуется.

## Diagnostic ping

В RunPod console → endpoint → Requests → New Request:

```json
{"input": {"diagnostic": true}}
```

Должен вернуть `{ok: true, fish_speech_import: true, cuda_available: true}`.

## Single segment test

```json
{
  "input": {
    "scene_id": "test",
    "segments": [{
      "segment_id": "s1",
      "text": "Привет, это тестовая фраза для Fish Speech.",
      "reference_audio_base64": "<base64 WAV 24kHz mono, 5-10 сек>",
      "reference_text": "Транскрипт референса слово в слово.",
      "language": "ru",
      "temperature": 0.7,
      "top_p": 0.7,
      "repetition_penalty": 1.2
    }],
    "segment_ids": ["s1"],
    "language": "ru"
  }
}
```

## Известные риски

- `fish_speech.inference.TTSInference` — публичный API 1.5, но при минорном
  апдейте могут поменять сигнатуру. Если падает — смотри upstream
  `fishaudio/fish-speech` examples/inference.py.
- Cold start с `PREFETCH_WEIGHTS=true` ~30 сек, без него ~2 минуты (HF download).
- На A5000 24GB одновременно влезает ~3-4 параллельных запроса.
