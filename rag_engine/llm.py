
import requests
import time

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b"


def ask_llm(question):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ],
        "stream": False
    }

    start_time = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    end_time = time.perf_counter()

    answer = result["message"]["content"]
    latency = end_time - start_time

    return answer, latency


if __name__ == "__main__":

    print("Welcome to LocalMind AI")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            answer, latency = ask_llm(question)

            print(f"\nAI: {answer}")
            print(f"Latency: {latency:.2f}s\n")

        except requests.exceptions.ConnectionError:
            print("Error: Ollama server is not running.")

        except requests.exceptions.Timeout:
            print("Error: Request timed out.")

        except requests.exceptions.RequestException as e:
            print(f"Request failed: {e}")