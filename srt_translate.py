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

Not: LM Studio'da Developer/Server sekmesinden sunucuyu başlatman ve modeli
yüklemiş olman gerekiyor (varsayılan adres: http://localhost:1234).
"""

import argparse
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
    pattern = re.compile(r"^(\d+)[\.\)]\s*(.*)$")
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


def main():
    parser = argparse.ArgumentParser(description="SRT altyazı dosyasını LM Studio ile Türkçeye çevirir.")
    parser.add_argument("input_srt", help="Girdi .srt dosyası")
    parser.add_argument("output_srt", help="Çıktı .srt dosyası")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk başına altyazı bloğu sayısı")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="LM Studio'da yüklü model ID'si")
    args = parser.parse_args()

    input_path = Path(args.input_srt)
    output_path = Path(args.output_srt)

    with input_path.open(encoding="utf-8") as f:
        subs = list(srt.parse(f.read()))

    print(f"{len(subs)} altyazı bloğu bulundu.")

    print("Stil/terim rehberi çıkarılıyor...")
    glossary = build_glossary(args.model, subs)
    print("Rehber:\n" + glossary + "\n")

    translated_contents = []
    prev_context_lines = []

    chunks = [subs[i : i + args.chunk_size] for i in range(0, len(subs), args.chunk_size)]
    for ci, chunk in enumerate(chunks):
        print(f"Chunk {ci + 1}/{len(chunks)} çevriliyor ({len(chunk)} blok)...")
        chunk_lines = [s.content.replace("\n", " ") for s in chunk]
        translated = translate_chunk(args.model, glossary, prev_context_lines, chunk_lines)
        translated_contents.extend(translated)
        prev_context_lines = translated[-CONTEXT_WINDOW_LINES:]

    for s, new_content in zip(subs, translated_contents):
        s.content = new_content

    with output_path.open("w", encoding="utf-8") as f:
        f.write(srt.compose(subs))

    print(f"Bitti. Çıktı dosyası: {output_path}")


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
