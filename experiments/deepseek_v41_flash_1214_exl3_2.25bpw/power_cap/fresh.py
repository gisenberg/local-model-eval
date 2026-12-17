import json,time,sys,urllib.request as u
P=["Write a Rust LRU cache with generic keys and unit tests.","Summarise the causes of the 1848 revolutions in Europe in about 500 words.","Design a PostgreSQL schema for a library with loans, holds and fines, and explain the indexes.","Write a short story about a lighthouse keeper who finds a radio.","Implement Dijkstra in Go with a binary heap and explain each step.","Explain how TLS 1.3's handshake works to a junior engineer."]
o=[]
for p in P:
    b={"messages":[{"role":"user","content":p}],"max_tokens":800,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
    r=json.load(u.urlopen(u.Request("http://127.0.0.1:8080/upstream/deepseek-v41-flash/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600)); o.append({"prompt":p,"usage":r["usage"],"text":r["choices"][0]["message"]["content"]}); print(round(r["usage"]["completion_tokens_per_sec"],1),r["usage"]["completion_tokens"],p[:45],flush=True)
json.dump(o,open(sys.argv[1],"w"),indent=1); print("mean",round(sum(x["usage"]["completion_tokens"] for x in o)/sum(x["usage"]["completion_time"] for x in o),1))
