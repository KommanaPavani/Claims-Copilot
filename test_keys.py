"""
Check that the Gemini and Groq API keys work.

Setup (once):
    pip install google-genai groq python-dotenv

Put your keys in a .env file next to this script:
    GEMINI_API_KEY=your_gemini_key
    GROQ_API_KEY=your_groq_key

Run:
    python test_keys.py
"""

import os

from dotenv import load_dotenv

load_dotenv()


def test_gemini():
    print("\n=== Gemini ===")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("FAIL: GEMINI_API_KEY is missing from .env")
        return

    from google import genai

    try:
        client = genai.Client(api_key=key)

        # Step 1: list models (checks the key, uses no generation quota)
        names = [m.name for m in client.models.list()]
        flash = [n for n in names if "flash" in n]
        print(f"Key accepted. {len(names)} models available.")
        print("Flash models you can use:", ", ".join(flash[:8]) or "none found")

        # Step 2: tiny generation test with the first Flash model
        if flash:
            model = flash[0].replace("models/", "")
            reply = client.models.generate_content(
                model=model, contents="Say hello in five words."
            )
            print(f"Test with {model}: {reply.text.strip()}")
        print("PASS: Gemini key works")
    except Exception as e:
        print(f"FAIL: {e}")


def test_groq():
    print("\n=== Groq ===")
    key = os.getenv("GROQ_API_KEY")
    if not key:
        print("FAIL: GROQ_API_KEY is missing from .env")
        return

    from groq import Groq

    try:
        client = Groq(api_key=key)

        # Step 1: list models
        names = [m.id for m in client.models.list().data]
        print(f"Key accepted. {len(names)} models available.")
        print("Models:", ", ".join(names[:8]))

        # Step 2: tiny generation test with the first chat model
        chat_models = [n for n in names if "whisper" not in n and "guard" not in n]
        if chat_models:
            model = chat_models[0]
            reply = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Say hello in five words."}],
                max_tokens=20,
            )
            print(f"Test with {model}: {reply.choices[0].message.content.strip()}")
        print("PASS: Groq key works")
    except Exception as e:
        print(f"FAIL: {e}")


if __name__ == "__main__":
    test_gemini()
    test_groq()
