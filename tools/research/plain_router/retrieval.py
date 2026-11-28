"""Compare frozen Qwen representations to bilingual examples without fitting weights."""
from sklearn.feature_extraction.text import TfidfVectorizer

def retrieve(questions, examples):
    references = [row["question"] for row in examples]
    utterances = references + questions
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(utterances), 4):
            enc = tokenizer(utterances[start:start+4], padding=True, return_tensors="pt")
            positions = (enc.attention_mask.cumsum(-1)-1).clamp(min=0)
            states = model.model(**enc, position_ids=positions, output_hidden_states=True,
                                 use_cache=False).hidden_states
            mask = enc.attention_mask.unsqueeze(-1)
            # Mean-pool at two depths so matching depends on the whole utterance.
            parts = [(state * mask).sum(1) / mask.sum(1) for state in (states[len(states)//2],states[-2])]
            vectors.append(torch.cat([torch.nn.functional.normalize(p) for p in parts], dim=1))
    vectors = torch.cat(vectors)
    n = len(examples)
    vectors = torch.nn.functional.normalize(vectors - vectors[:n].mean(0))
    semantic = vectors[n:] @ vectors[:n].T
    spelling = TfidfVectorizer(analyzer="char_wb",ngram_range=(2,4),sublinear_tf=True).fit(references)
    overlap = (spelling.transform(questions) @ spelling.transform(references).T).toarray()
    similarity = .72 * semantic + .28 * torch.as_tensor(overlap, dtype=semantic.dtype)
    outputs = []
    for row in similarity:
        evidence = {}
        for op in labels.values():
            indices = [i for i, e in enumerate(examples) if e["op"] == op]
            top = sorted(indices, key=lambda i: float(row[i]), reverse=True)[:2]
            evidence[op] = (.7*float(row[top[0]])+.3*float(row[top[1]]), top[0])
        op = max(evidence,key=lambda k:evidence[k][0])
        outputs.append((op, references[evidence[op][1]]))
    return outputs

def exemplar_candidate(questions, examples):
    choices = retrieve(questions,examples)
    extract = ("Copy only the named room or literal text from the user's question. Keep the original language and "
               "spelling. Exclude the article, measurements, instructions and filler. Without a specific name, say NONE.")
    result = []
    for start in range(0, len(questions), 4):
        batch = questions[start:start+4]
        routes = choices[start:start+4]
        active = [i for i,(op,_) in enumerate(routes) if op not in {"clarify","unsupported"}]
        targets = [None]*len(batch)
        if active:
            chats = [[{"role":"system","content":extract},{"role":"user","content":batch[i]}] for i in active]
            prompts = tokenizer.apply_chat_template(chats,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs = tokenizer(prompts,return_tensors="pt",padding=True)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=20,do_sample=False,pad_token_id=tokenizer.pad_token_id)
            for i,s in zip(active,tokenizer.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True),strict=True):
                targets[i] = s.strip()
        for q,(op,nearest),raw in zip(batch,routes,targets,strict=True):
            target = grounded_name(raw,q)
            if op not in {"clarify","unsupported"} and target is None:
                op = "clarify"
            feet = re.search(r"\b(?:square\s+(?:feet|foot)|sq\.?\s*ft|ft[²2]|quadratfu(?:ß|ss))\b",q,re.I)
            unit = ("ft2" if feet else "m2") if op=="measure_room" else None
            result.append(dict(question=q,op=op,target=target,unit=unit,raw_target=raw,nearest_example=nearest))
    return result
