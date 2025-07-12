import os
from dotenv import load_dotenv
from openai import OpenAI
from langfuse import Langfuse

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
langfuse = Langfuse()

def ask(question: str) -> str:
    trace = langfuse.trace(name="qa_trace", metadata={"question": question})
    span = trace.span(name="chat", input={"question": question})
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": question}],
        )
        answer = response.choices[0].message.content.strip()
        span.output = {"answer": answer}
        return answer
    finally:
        span.end()
        
if __name__ == "__main__":
    print("Question and answer system (type 'exit' to exit)")
    while True:
        user_input = input("Ask：")
        if user_input.strip().lower() == "exit":
            break
        answer = ask(user_input)
        print(f"Answer：{answer}\n")        