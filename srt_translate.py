#!/usr/bin/env python3
"""
SRT altyazı dosyasını LM Studio üzerinden (local, OpenAI-uyumlu API) Türkçeye çevirir.

Yöntem:
  1. Filmin ilk N satırından sabit boyutlu bir "stil ve terim rehberi" (glossary) çıkarır.
     Bu rehber her chunk'ın sistem promptuna eklenir, VRAM/hesaplama maliyeti sabit kalır.
  2. Altyazıları küçük chunk'lara böler (varsayılan 25 blok).
  3. Her chunk'ı çevirirken bir önceki chunk'ın son birkaç çevrilmiş satırını
     "önceki bağlam" olarak ekler (kayan pencere) - yerel akışı korumak için.
  4. Model çıktısındaki satır sayısını girdiyle karşılaştırıp doğrular, uyuşmazsa yeniden dener.
  5. Timestamp'lere hiç dokunmaz - sadece metin alanlarını değiştirir.

Kurulum:
  pip install srt requests

Kullanım:
  python srt_translate.py girdi.srt cikti.srt
  python srt_translate.py girdi.srt cikti.srt --chunk-size 30 --model qwen2.5-7b-instruct
  python srt_translate.py girdi.srt cikti.srt --restart   # progress'i sıfırlayıp baştan başla

Not: LM Studio'da Developer/Server sekmesinden sunucuyu başlatman ve modeli
yüklemiş olman gerekiyor (varsayılan adres: http://localhost:1234).
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
import srt

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
DEFAULT_MODEL = "qwen2.5-7b-instruct"
DEFAULT_CHUNK_SIZE = 25
CONTEXT_WINDOW_LINES = 4
GLOSSARY_SAMPLE_LINES = 150
MAX_RETRIES = 3
REQUEST_TIMEOUT = 300


# ---------------------------------------------------------------------------
# Yardımcı dosya yolları
# ---------------------------------------------------------------------------

def _progress_path(output_path: Path) -> Path:
    return output_path.parent / f"{output_path.name}.progress.json"


def _glossary_path(output_path: Path) -> Path:
    return output_path.parent / f"{output_path.name}.glossary.txt"


# ---------------------------------------------------------------------------
# Progress kaydet / yükle
# ---------------------------------------------------------------------------

def save_progress(output_path: Path, input_file: str, total_subs: int,
                  chunk_size: int, model: str, completed_chunks: int,
                  total_chunks: int, last_context_lines: list[str]):
    data = {
        "input_file": input_file,
        "total_subs": total_subs,
        "chunk_size": chunk_size,
        "model": model,
        "completed_chunks": completed_chunks,
        "total_chunks": total_chunks,
        "last_context_lines": last_context_lines,
    }
    _progress_path(output_path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_progress(output_path: Path) -> dict | None:
    p = _progress_path(output_path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Glossary kaydet / yükle
# ---------------------------------------------------------------------------

def save_glossary(output_path: Path, glossary: str):
    _glossary_path(output_path).write_text(glossary, encoding="utf-8")


def load_glossary(output_path: Path) -> str | None:
    p = _glossary_path(output_path)
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Temizlik (başarıyla tamamlanınca)
# ---------------------------------------------------------------------------

def cleanup_state_files(output_path: Path):
    for p in (_progress_path(output_path), _glossary_path(output_path)):
        if p.exists():
            p.unlink()


# ---------------------------------------------------------------------------
# ETA formatlama
# ---------------------------------------------------------------------------

def format_eta(seconds: float) -> str:
    if seconds < 0:
        return "?"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}sn"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}dk {secs:02d}sn"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}sa {minutes:02d}dk"


# ---------------------------------------------------------------------------
# LLM iletişimi
# ---------------------------------------------------------------------------

def call_llm(model, messages, temperature=0.3, max_tokens=2048):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    resp = requests.post(LM_STUDIO_URL, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def build_glossary(model, subs):
    sample = subs[:GLOSSARY_SAMPLE_LINES]
    sample_text = "\n".join(f"{i + 1}. {s.content}" for i, s in enumerate(sample))
    system = (
        "Sen bir altyazı çevirmeni asistanısın. Sana bir filmden örnek diyalog satırları "
        "verilecek. Bu satırlardan yola çıkarak kısa bir 'stil ve terim rehberi' çıkar. "
        "Rehber şunları içermeli: karakter isimleri (varsa), tekrar eden özel terimler ve "
        "bunların nasıl çevrilmesi gerektiği, hitap şekli (sen/siz), genel ton "
        "(resmi/samimi/argo vb). Rehberi kısa, madde madde ve en fazla 150 kelime ile yaz. "
        "Sadece rehberi yaz, başka açıklama ekleme."
    )
    user = f"Örnek diyalog satırları:\n{sample_text}"
    return call_llm(
        model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=500,
    )


def build_translation_prompt(glossary, prev_context_lines, chunk_lines):
    system = (
        "Sen profesyonel bir altyazı çevirmenisin. Görevin altyazı satırlarını doğal, "
        "akıcı Türkçeye çevirmek.\n\n"
        f"STİL VE TERİM REHBERİ:\n{glossary}\n\n"
        "KURALLAR:\n"
        "- Sadece çeviriyi ver, açıklama, yorum veya ek metin ekleme.\n"
        "- Girdideki satır sayısı ile çıktıdaki satır sayısı birebir aynı olmalı.\n"
        "- Her satırı 'NUMARA. çeviri' formatında, girdiyle aynı sırada döndür.\n"
        "- Satırları birleştirme veya bölme, orijinal satır yapısını koru.\n"
        "- 'ÖNCEKİ BAĞLAM' sadece devamlılık için referanstır, onu çevirme, tekrar etme."
    )
    context_block = ""
    if prev_context_lines:
        context_block = (
            "ÖNCEKİ BAĞLAM (çevirme, sadece referans):\n"
            + "\n".join(prev_context_lines)
            + "\n\n"
        )
    numbered_input = "\n".join(f"{i + 1}. {line}" for i, line in enumerate(chunk_lines))
    user = f"{context_block}ÇEVRİLECEK SATIRLAR:\n{numbered_input}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_model_output(output, expected_count):
    pattern = re.compile(r"^(\d+)[\.)\]]\s*(.*)$")
    parsed = {}
    for line in output.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = pattern.match(line)
        if m:
            parsed[int(m.group(1))] = m.group(2).strip()
    if len(parsed) != expected_count or any((i + 1) not in parsed for i in range(expected_count)):
        return None
    return [parsed[i + 1] for i in range(expected_count)]


def translate_chunk(model, glossary, prev_context_lines, chunk_lines):
    for attempt in range(1, MAX_RETRIES + 1):
        messages = build_translation_prompt(glossary, prev_context_lines, chunk_lines)
        output = call_llm(model, messages, temperature=0.3, max_tokens=2048)
        parsed = parse_model_output(output, len(chunk_lines))
        if parsed is not None:
            return parsed
        print(f"  Uyarı: satır sayısı uyuşmadı (deneme {attempt}/{MAX_RETRIES}), tekrar deneniyor...")
        time.sleep(1)
    raise RuntimeError(
        "Model çıktısı arka arkaya satır sayısı uyuşmazlığı verdi. "
        "Chunk boyutunu küçültmeyi veya modeli değiştirmeyi deneyin."
    )


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SRT altyazı dosyasını LM Studio ile Türkçeye çevirir.")
    parser.add_argument("input_srt", help="Girdi .srt dosyası")
    parser.add_argument("output_srt", help="Çıktı .srt dosyası")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk başına altyazı bloğu sayısı")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="LM Studio'da yüklü model ID'si")
    parser.add_argument("--restart", action="store_true", help="Önceki ilerlemeyi sıfırlayıp baştan başlat")
    args = parser.parse_args()

    input_path = Path(args.input_srt)
    output_path = Path(args.output_srt)

    # --restart: durum dosyalarını ve çıktıyı temizle
    if args.restart:
        cleanup_state_files(output_path)
        if output_path.exists():
            output_path.unlink()
        print("Önceki ilerleme sıfırlandı, baştan başlanıyor.\n")

    with input_path.open(encoding="utf-8") as f:
        subs = list(srt.parse(f.read()))

    print(f"{len(subs)} altyazı bloğu bulundu.")

    chunks = [subs[i : i + args.chunk_size] for i in range(0, len(subs), args.chunk_size)]
    total_chunks = len(chunks)

    # Resume kontrolü
    progress = load_progress(output_path)
    start_chunk = 0
    prev_context_lines: list[str] = []

    if progress is not None:
        # Parametre uyum kontrolü
        mismatches = []
        if progress["input_file"] != str(input_path):
            mismatches.append(f"input dosyası ({progress['input_file']} → {input_path})")
        if progress["chunk_size"] != args.chunk_size:
            mismatches.append(f"chunk boyutu ({progress['chunk_size']} → {args.chunk_size})")
        if progress["model"] != args.model:
            mismatches.append(f"model ({progress['model']} → {args.model})")

        if mismatches:
            print(
                f"UYARI: Kaydedilmiş ilerleme farklı parametrelerle oluşturulmuş: "
                f"{', '.join(mismatches)}.\n"
                f"Sıfırdan başlatmak için --restart kullanın.",
                file=sys.stderr,
            )
            sys.exit(1)

        start_chunk = progress["completed_chunks"]
        prev_context_lines = progress.get("last_context_lines", [])

        if start_chunk >= total_chunks:
            print("Tüm chunk'lar zaten çevrilmiş. Temizlik yapılıyor...")
            cleanup_state_files(output_path)
            print(f"Bitti. Çıktı dosyası: {output_path}")
            return

        print(
            f"Önceki ilerleme bulundu: {start_chunk}/{total_chunks} chunk tamamlanmış. "
            f"Kaldığı yerden devam ediliyor...\n"
        )

    # Glossary: dosyadan oku veya oluştur
    glossary = load_glossary(output_path)
    if glossary is not None:
        print("Stil/terim rehberi dosyadan yüklendi.")
        print("Rehber:\n" + glossary + "\n")
    else:
        print("Stil/terim rehberi çıkarılıyor...")
        glossary = build_glossary(args.model, subs)
        save_glossary(output_path, glossary)
        print("Rehber:\n" + glossary + "\n")

    # Çeviri döngüsü
    chunk_durations: list[float] = []

    for ci in range(start_chunk, total_chunks):
        chunk = chunks[ci]
        remaining = total_chunks - ci

        # ETA hesapla
        eta_str = ""
        if chunk_durations:
            avg_duration = sum(chunk_durations) / len(chunk_durations)
            eta_seconds = avg_duration * (remaining - 1)  # mevcut chunk hariç
            eta_str = f"  [ETA: {format_eta(eta_seconds)}]"

        print(f"Chunk {ci + 1}/{total_chunks} çevriliyor ({len(chunk)} blok)...{eta_str}")

        chunk_lines = [s.content.replace("\n", " ") for s in chunk]

        t0 = time.time()
        translated = translate_chunk(args.model, glossary, prev_context_lines, chunk_lines)
        elapsed = time.time() - t0
        chunk_durations.append(elapsed)

        print(f"  Tamamlandı ({format_eta(elapsed)})")

        prev_context_lines = translated[-CONTEXT_WINDOW_LINES:]

        # Çevrilen chunk'ın altyazılarını output dosyasına append et
        chunk_subs = []
        for s, new_content in zip(chunk, translated):
            sub_copy = srt.Subtitle(
                index=s.index,
                start=s.start,
                end=s.end,
                content=new_content,
                proprietary=s.proprietary,
            )
            chunk_subs.append(sub_copy)

        with output_path.open("a", encoding="utf-8") as f:
            f.write(srt.compose(chunk_subs))

        # Progress kaydet
        save_progress(
            output_path,
            input_file=str(input_path),
            total_subs=len(subs),
            chunk_size=args.chunk_size,
            model=args.model,
            completed_chunks=ci + 1,
            total_chunks=total_chunks,
            last_context_lines=prev_context_lines,
        )

    # Tamamlandı — durum dosyalarını temizle
    cleanup_state_files(output_path)

    total_time = sum(chunk_durations)
    print(f"\nBitti. Çıktı dosyası: {output_path}  (toplam süre: {format_eta(total_time)})")


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        print(
            "HATA: LM Studio sunucusuna bağlanılamadı. "
            "LM Studio'da Developer/Server sekmesinden sunucuyu başlattığından "
            "ve http://localhost:1234 adresinde çalıştığından emin ol.",
            file=sys.stderr,
        )
        sys.exit(1)
