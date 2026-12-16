import json, time
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from supabase import create_client

st.set_page_config(page_title="AI Story Bot", page_icon="📖")
S = st.secrets
client = genai.Client(api_key=S["GEMINI_API_KEY"])
sb = create_client(S["SUPABASE_URL"], S["SUPABASE_KEY"])
MODEL = S.get("MODEL", "gemini-3.8-flash")
EMBED = S.get("EMBED_MODEL", "text-embedding-004")

# ---------- password gate (app public hai, isliye zaroori) ----------
if not st.session_state.get("ok"):
    pw = st.text_input("Password", type="password")
    if pw and pw == S["APP_PASSWORD"]:
        st.session_state.ok = True
        st.rerun()
    st.stop()

SYSTEM = ("Tum ek kahani writer ho. Hamesha Hinglish (Roman script) mein likho. "
  "Tumhe MEMORY di jaayegi. Har character/NPC ka past, relationships, "
  "personality aur storyline us memory ke mutabik 100% consistent rakho. "
  "Koi purani baat mat bhoolo, mat badlo. Zaroorat ho to naye characters "
  "khud la sakte ho, poochne ki zaroorat nahi. Kahani lambi aur detail mein likho.")

def retry(fn, tries=4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(8 * (i + 1))

def llm(p, system=SYSTEM, js=False):
    cfg = types.GenerateContentConfig(
        system_instruction=system, temperature=1.0, max_output_tokens=8000,
        response_mime_type="application/json" if js else None)
    return retry(lambda: client.models.generate_content(
        model=MODEL, contents=p, config=cfg)).text

def embed_many(texts):
    r = retry(lambda: client.models.embed_content(model=EMBED, contents=texts))
    return [e.values for e in r.embeddings]

# ---------- database helpers ----------
def get(k, d=""):
    r = sb.table("meta").select("v").eq("k", k).execute().data
    return r[0]["v"] if r else d

def put(k, v):
    sb.table("meta").upsert({"k": k, "v": v}).execute()

def fetch_all(table, cols, order):
    out, i = [], 0
    while True:                     # Supabase ek baar mein ~1000 rows deta hai
        r = sb.table(table).select(cols).order(order).range(i, i + 999).execute().data
        out += r
        if len(r) < 1000:
            return out
        i += 1000

def add_char(name, role="NPC", rel="unknown", about=""):
    sb.table("chars").upsert(
        {"name": name, "role": role, "rel": rel, "about": about},
        on_conflict="name", ignore_duplicates=True).execute()

def add_mems(items):                # items = [(name, part, text), ...]
    if not items:
        return
    embs = embed_many([f"{n}: {t}" for n, _, t in items])
    rows = [{"name": n, "part": p, "text": t, "emb": e}
            for (n, p, t), e in zip(items, embs)]
    sb.table("mem").insert(rows).execute()

def roster():
    rows = fetch_all("chars", "name,role,rel,about", "name")
    return "\n".join(f"- {r['name']} [{r['role']}] rel_with_main={r['rel']}; "
                     f"{(r['about'] or '')[:80]}" for r in rows)

def recall(query, k=40):
    rows = fetch_all("mem", "id,name,part,text,emb", "id")
    if not rows:
        return []
    q = np.array(embed_many([query])[0])
    sc = []
    for r in rows:
        v = np.array(r["emb"])
        sc.append((float(q @ v / (np.linalg.norm(q) * np.linalg.norm(v) + 1e-9)),
                   r["name"], r["part"], r["text"]))
    sc.sort(reverse=True)
    return sc[:k]

def build_context(instr, tail):
    main = get("main")
    names = [r["name"] for r in fetch_all("chars", "name", "name")]
    scene = (instr + " " + tail).lower()
    active = {main} | {n for n in names if n.lower() in scene}
    hits = recall(instr + "\n" + tail[-1500:])
    active |= {n for _, n, _, _ in hits[:15]}
    out = [f"BRIEF: {get('brief')}\nMAIN: {main}", f"ROSTER (sab characters):\n{roster()}"]
    for n in active:
        c = sb.table("chars").select("role,rel,about,summary").eq("name", n).execute().data
        if not c:
            continue
        c = c[0]
        rec = (sb.table("mem").select("part,text").eq("name", n)
               .order("id", desc=True).limit(12).execute().data)
        out.append(f"\n## {n} [{c['role']}] rel={c['rel']}\nAbout: {c['about']}\n"
                   f"Summary: {c['summary']}\nHaal ki yaadein:\n"
                   + "\n".join(f"  (part {m['part']}) {m['text']}" for m in reversed(rec)))
    out.append("\nPURANI PRASANGIK YAADEIN (recall):\n"
               + "\n".join(f"- (part {p}) {n}: {t}" for _, n, p, t in hits))
    ev = sb.table("parts").select("n,events").order("n", desc=True).limit(8).execute().data
    out.append("\nHAAL KI GHATNAYEIN:\n"
               + "\n".join(f"part {e['n']}: {e['events']}" for e in reversed(ev)))
    return "\n".join(out)

def extract(part_no, text):
    p = (f"Roster:\n{roster()}\n\nStory part {part_no}:\n{text}\n\nJSON do:\n"
      '{"events":"is part ka 3-5 line summary",'
      '"characters":[{"name":"","role":"NPC","rel":"main ke saath relationship",'
      '"about":"naya character ho to parichay","memories":["is character ke saath is part '
      'mein kya hua, kisse kya bola/kiya, kya raaz pata chala, uski halat/lokation/rishte"]}]}\n'
      "Har naya character zaroor add karo. Har us character ke liye jo is part mein tha, "
      "kam se kam ek yaad likho. Koi detail mat chhodo.")
    try:
        d = json.loads(llm(p, "Sirf valid JSON do.", js=True))
    except Exception:
        d = {"events": text[:300], "characters": []}
    sb.table("parts").upsert({"n": part_no, "text": text, "events": d.get("events", "")}).execute()
    items = []
    for c in d.get("characters", []):
        nm = (c.get("name") or "").strip()
        if not nm:
            continue
        add_char(nm, c.get("role", "NPC"), c.get("rel", "unknown"), c.get("about", ""))
        if c.get("rel"):
            sb.table("chars").update({"rel": c["rel"]}).eq("name", nm).execute()
        items += [(nm, part_no, m) for m in c.get("memories", [])]
    add_mems(items)

def consolidate():
    for r in fetch_all("chars", "name", "name"):
        n = r["name"]
        ms = fetch_all_mem_for(n)
        if len(ms) < 25:
            continue
        s = llm(f"{n} ki ye saari yaadein 200 shabdon ke Hinglish summary mein likho, "
                "koi important raaz/rishta/ghatna mat chhodo:\n" + "\n".join(ms[-300:]),
                "Tum summarizer ho.")
        sb.table("chars").update({"summary": s}).eq("name", n).execute()

def fetch_all_mem_for(n):
    r = sb.table("mem").select("text").eq("name", n).order("id").limit(1000).execute().data
    return [x["text"] for x in r]

def last_part():
    r = sb.table("parts").select("n").order("n", desc=True).limit(1).execute().data
    return r[0]["n"] if r else 0

def write_part(part_no, instr, tail):
    ctx = build_context(instr, tail)
    return llm(f"MEMORY:\n{ctx}\n\nPichle part ka ant:\n{tail}\n\n"
               f"Part {part_no} likho. Instruction: {instr}")

def generate(instr):
    n = last_part() + 1
    tail = ""
    if n > 1:
        tail = sb.table("parts").select("text").eq("n", n - 1).execute().data[0]["text"][-3000:]
    with st.spinner(f"Part {n} likh raha hoon..."):
        t = write_part(n, instr, tail)
        sb.table("parts").upsert({"n": n, "text": t, "events": ""}).execute()
        extract(n, t)
        if n % 10 == 0:
            consolidate()

# ---------- UI ----------
st.title("📖 AI Story Bot")

if not get("main"):
    st.subheader("Nayi story")
    with st.form("setup"):
        main = st.text_input("Main character ka naam")
        main_about = st.text_input("Main character ke baare mein ek line")
        st.caption("Baaki characters (1 ho ya 10 ya zyada, '+' se rows badhao). "
                   "Relationship = main character ke saath.")
        df = st.data_editor(
            pd.DataFrame({"naam": [""], "relationship": [""], "parichay": [""]}),
            num_rows="dynamic", use_container_width=True)
        brief = st.text_area("Story ka brief description")
        prompt = st.text_area("Story ka prompt / instructions")
        go = st.form_submit_button("Story shuru karo")
    if go and main.strip():
        main = main.strip()
        add_char(main, "MAIN", "-", main_about)
        items = [(main, 0, main_about)] if main_about else []
        for _, r in df.iterrows():
            nm = str(r["naam"]).strip()
            if not nm:
                continue
            rel = str(r["relationship"]).strip() or "stranger"
            ab = str(r["parichay"]).strip()
            add_char(nm, "NPC", rel, ab)
            items += [(nm, 0, f"{main} ke saath relationship: {rel}")]
            if ab:
                items += [(nm, 0, ab)]
        add_mems(items)
        put("brief", brief); put("prompt", prompt); put("main", main)
        generate(f"Prompt: {prompt}. Kahani ki shuruaat karo.")
        st.rerun()
else:
    with st.sidebar:
        st.header("Characters")
        st.text(roster())
        parts_all = fetch_all("parts", "n,text", "n")
        full = "\n\n".join(f"--- Part {p['n']} ---\n{p['text']}" for p in parts_all)
        st.download_button("Story download (txt)", full, "story.txt")

    for p in fetch_all("parts", "n,text", "n"):
        with st.chat_message("assistant"):
            st.markdown(f"**Part {p['n']}**\n\n{p['text']}")

    c1, c2 = st.columns(2)
    if c1.button("➡️ Aage badhao"):
        generate("Story natural tareeke se aage badhao, naye NPCs aa sakte hain.")
        st.rerun()
    twist = st.chat_input("Twist ya instruction likho...")
    if twist:
        generate(twist)
        st.rerun()
