import time
from backend import stream_trip

query = input("Where would you like to go? ").strip()
if not query:
    query = "Plan 7 day trip to Japan from hyderabad"
    print(f"No input given, using default: {query}")

start = time.time()
final_answer = ""

for node, update in stream_trip(query):
    print(f"[{time.time() - start:5.1f}s] finished: {node}", flush=True)
    if node == "final_agent":
        final_answer = update["messages"][-1].content

print("\n" + "=" * 80 + "\n")
print(final_answer)
