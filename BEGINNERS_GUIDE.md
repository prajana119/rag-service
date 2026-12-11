# Beginner's Guide: How This Project Works

You don't need any technical background to read this. It explains what the project does, why each piece exists, and what each file is for, using everyday comparisons.

---

## 1. What does this project do?

Imagine a company has many policy documents: leave rules, expense rules, security rules. An employee wants to ask, *"How many days of annual leave do I get?"* and get a short, correct answer, without reading 6 documents.

This project is a **question-answering service** for those documents. You send it a question, and it sends back:

- an **answer** ("24 days of paid annual leave per calendar year"), and
- the **source** it came from (which document and which passage), so you can check it.

If the documents don't contain the answer (for example, "Who is the CEO?"), it says **"I don't know"** instead of making something up.

### What is "RAG"?
RAG stands for **Retrieval-Augmented Generation**. It sounds scary but it is just an open-book exam:

1. **Retrieval:** find the pages in the book that are relevant to the question.
2. **Generation:** write the answer using only those pages.

An AI that answers from memory can make things up. An AI that is *handed the right pages* and told "answer only from these" is far more trustworthy.

---

## 2. The big picture (one picture, three steps)

```
STEP A: PREPARE (done once)            STEP B: ASK (every question)
-------------------------------        --------------------------------------
Policy documents                       "How long is the probation period?"
      |                                          |
      v                                          v
Cut into small pieces ("chunks")       Turn the question into numbers
      |                                          |
      v                                          v
Turn each piece into numbers           Find the chunks with the most similar numbers
      |                                          |
      v                                          v
Save in a database                     Give those chunks to the AI -> get an answer
                                                 |
                                                 v
                                       Return answer + sources
```

### The key idea: "turning text into numbers" (embeddings)
Computers can't compare meaning directly, but they can compare numbers. An **embedding** turns a piece of text into a long list of numbers so that texts with similar meaning get similar numbers. Think of it like giving every sentence a **GPS coordinate on a map of meaning**. Sentences about leave sit close together; sentences about passwords sit somewhere else. To answer a question, we find its coordinate and look for the nearest chunks. The closeness score (0 to 1) is called **similarity**.

---

## 3. What's in the folder?

```
rag-service/
├── app/                 <- the actual program
│   ├── main.py          <- the front door: receives questions from users
│   ├── chain.py         <- the brain: coordinates search + answer
│   ├── ingest.py        <- the librarian: reads documents and files them away
│   ├── providers.py     <- the "workers": make numbers from text, write answers
│   ├── store.py         <- the filing cabinet: saves and searches chunks
│   ├── schemas.py       <- the rules for what a valid question/answer looks like
│   ├── models.py        <- tiny definitions of "Chunk" and "ScoredChunk"
│   ├── config.py        <- the settings panel
│   └── logging_conf.py  <- the diary: records what happened
├── data/sample_policies/ <- the 6 sample policy documents (plain text files)
├── data/policies/       <- your own uploads (created when you upload)
├── evals/               <- the exam: checks how good the answers are
├── tests/               <- automatic checks that nothing is broken
├── Dockerfile, docker-compose.yml   <- packaging for running on any computer
├── requirements.txt     <- the shopping list of outside tools needed
├── .env.example         <- template for secret settings (like your API key)
└── .github/workflows/ci.yml   <- robot that runs the checks on every code change
```

---

## 4. Each file explained

### `data/sample_policies/*.md`: the knowledge
Six short documents (leave, expenses, remote work, security, onboarding, code of conduct). `.md` means "Markdown", a plain text file where `#` marks headings and `-` marks bullet points. You can open them in Notepad. **If you want the service to know about something new, add a `.md` file here.**

### `app/models.py`: the labels
Defines two simple "containers":
- **Chunk:** one small piece of a document: an `id`, which file it came from (`source`), which heading (`section`), and the text (`content`).
- **ScoredChunk:** a chunk plus its similarity `score` for the current question.

### `app/config.py`: the settings panel
All adjustable knobs in one place, so you never hunt through the code:

| Setting | What it means | Default |
|---|---|---|
| `provider` | `fake` = free offline mode, `openai` = real AI | `fake` |
| `store` | `memory` = temporary, `pgvector` = real database | `memory` |
| `top_k` | how many chunks to fetch per question | 4 |
| `chunk_size` / `chunk_overlap` | size of each piece / how much neighbours share | 800 / 100 characters |
| abstain threshold | below this similarity we say "I don't know" | 0.15 offline, 0.30 OpenAI |

Settings can come from a file named `.env` (where your secret OpenAI key goes). Never share or upload that file.

### `app/ingest.py`: the librarian (Step A)
1. Reads every `.md` file in `data/policies`.
2. **Splits it by headings** (so a chunk never mixes "Sick Leave" with "Parental Leave").
3. If a section is long, cuts it into ~800-character **chunks** with a little overlap, so a sentence sitting on a cut isn't lost.
4. Sticks the heading on the front of each chunk (e.g. `Travel: - Economy class is...`), so the topic isn't lost.
5. Gives each chunk an ID made from its content. Running ingestion twice never creates duplicates, because the same text gives the same ID.
6. Converts chunks to numbers and saves them.

### `app/providers.py`: the workers
Two jobs: **make numbers from text** (embedder) and **write answers** (LLM, a "large language model" like ChatGPT). There are two versions of each:

- **OpenAI version:** the real thing. Better quality, needs a key, costs a little money.
- **Fake version:** a simple stand-in that runs on your laptop for free. The fake embedder counts words; the fake answerer picks the best-matching sentence from the chunks. It's not smart, but it's predictable, so we can test the whole system without internet or cost.

This file also holds the **instructions given to the AI** (the "prompt"): *"Answer using ONLY the numbered passages. If the answer isn't there, say you don't know."*

### `app/store.py`: the filing cabinet
Saves chunks with their numbers and finds the closest ones to a question. Two versions:
- **InMemoryStore:** keeps everything in the computer's memory. Fast and simple, but forgotten when the program stops.
- **PgVectorStore:** saves into **PostgreSQL** (a database) with the **pgvector** add-on, which is built for "find the nearest numbers". This is the production version: data persists.

### `app/chain.py`: the brain
The `ask()` function is the heart of the project, in plain steps:
1. Turn the question into numbers.
2. Fetch the top 4 most similar chunks.
3. If even the best chunk is not similar enough, **stop and say "I don't know"** (saves money, avoids guessing).
4. Otherwise give the chunks to the AI to write an answer.
5. If the AI says it doesn't know, return "I don't know."
6. Otherwise return the answer with sources. The sources are **the real chunks we retrieved**, not text the AI typed, so citations can't be invented.

### `app/schemas.py`: the rules at the door
Uses a tool called **Pydantic** to check every incoming question: it must be 3 to 500 characters, not just spaces, and `top_k` must be 1 to 10. Bad requests are rejected with a clear error before they reach the brain. Also defines the shape of the reply.

### `app/main.py`: the front door
Uses **FastAPI**, a tool that turns Python functions into a web service. It exposes three "endpoints" (addresses you can send requests to):

| Address | What it does |
|---|---|
| `POST /ask` | send a question, get an answer + sources |
| `POST /ingest` | re-read the documents and re-save them |
| `GET /health` | "are you alive?" check |

It also attaches a unique **request ID** to every call and logs how long it took. If something breaks underneath (e.g. database down), it returns a clean "502" error instead of crashing.

### `app/logging_conf.py`: the diary
Writes one tidy line per event, like `{"msg": "ask", "abstained": false, "top_score": 0.24, "latency_ms": 1.8}`. When something goes wrong in real use, these logs are how you find out why.

### `evals/`: the exam
How do you know the answers are *good*? You test them.
- `eval_set.jsonl` is the answer key: 29 questions, each with the file it should come from and words the answer should contain. 5 of them are trick questions with no answer ("Who is the CEO?") where the right behaviour is "I don't know".
- `run_eval.py` asks all 29 and scores:
  - **hit_rate:** did we find the right document? (1.00 = always)
  - **answer_accuracy:** did the answer contain the right fact?
  - **abstain_accuracy:** did it correctly refuse the trick questions?
- If a score drops below the minimum, it exits with an error, so a bad change gets noticed.

### `tests/`: the safety net
Small automatic checks (23 of them): "does chunking keep headings?", "does a 2-character question get rejected?", "does a CEO question get refused?". Run them after any change to see if you broke something.

### Packaging files
- **requirements.txt:** the list of outside libraries to install.
- **Dockerfile:** a recipe that packages the app so it runs identically on any computer.
- **docker-compose.yml:** starts the app **and** the database together with one command.
- **.github/workflows/ci.yml:** a robot on GitHub that runs the tests and the exam whenever you upload new code.

---

## 5. Following one question all the way through

You ask: **"How long is the probation period?"**

1. `main.py` receives it at `/ask`. `schemas.py` checks it's valid.
2. `chain.py` asks the embedder to turn the question into numbers.
3. `store.py` compares those numbers against all 20 saved chunks and returns the 4 closest. The best is the "First Weeks" chunk from `onboarding_guide.md`.
4. The best similarity clears the threshold, so we continue.
5. The AI is handed the 4 chunks and the rule "answer only from these."
6. It answers: *"The probation period is 3 months, with a review meeting at the end."*
7. The reply includes the answer and the source (`onboarding_guide.md`, section "First Weeks").
8. `logging_conf.py` writes a diary line with the time taken.

---

## 6. Try it yourself

You need **Python** installed. Open a terminal in the `rag-service` folder.

```powershell
.venv\Scripts\activate              # turn on the project's private toolbox
pytest -q                           # run the 23 checks -> expect "23 passed"
python -m evals.run_eval            # run the exam -> see the scores
uvicorn app.main:app --reload       # start the service
```

Then open **http://localhost:8000/docs** in your browser. FastAPI builds a free test page there: click `POST /ask` -> **Try it out** -> type a question -> **Execute**.

### Experiments that teach you a lot
1. **Add knowledge:** create `data/policies/holidays.md` with a few bullets, restart, and ask about it.
2. **Break it on purpose:** in `config.py` change the offline threshold to `0.9` and see everything become "I don't know"; set it to `0.0` and see how it changes.
3. **Change `top_k`:** send `{"question": "...", "top_k": 1}` and see how many sources come back.
4. **Read the logs:** watch the terminal while you ask questions.

---

## 7. Glossary

| Word | Plain meaning |
|---|---|
| **API** | a menu of requests one program can send another |
| **Endpoint** | one item on that menu (like `/ask`) |
| **LLM** | the AI that writes text (like ChatGPT) |
| **Prompt** | the instructions and material given to the AI |
| **Chunk** | a small piece of a document |
| **Embedding** | text converted to a list of numbers that captures meaning |
| **Vector database** | a database that finds "closest numbers" fast (pgvector) |
| **Similarity score** | how close two meanings are (0 = unrelated, 1 = identical) |
| **Abstain** | refuse to answer when unsure |
| **Hallucination** | an AI confidently making things up |
| **Eval** | an exam that scores how good the system is |
| **Idempotent** | doing it twice gives the same result as doing it once |
| **Docker** | a way to package software so it runs the same everywhere |
| **Environment variable / `.env`** | settings and secrets kept outside the code |

---

## 8. What you should be able to say about this project

> "I built a service that answers questions over company policy documents. It splits documents into chunks, converts them to embeddings stored in PostgreSQL with pgvector, retrieves the closest chunks for a question, and has an LLM answer using only that context, returning the source passages. It refuses when the documents don't contain the answer. I measure quality with an eval set (retrieval hit-rate, answer accuracy, correct refusals) that runs in CI, and it's packaged with Docker."

**Be honest about one thing:** the sample numbers in the README were produced with the free offline mode. Run it once with the real OpenAI mode (see the main `README.md`) before quoting scores to anyone.
