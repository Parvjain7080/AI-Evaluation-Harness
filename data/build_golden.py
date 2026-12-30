"""Builds golden_dataset.json and sample_dataset.csv from the facts below.

Run from the project root:  python data/build_golden.py
Each fact is one knowledge-base passage plus two questions answerable from it.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.schemas.cases import CaseIn
from backend.services.dataset_io import cases_to_csv

OUT_DIR = Path(__file__).resolve().parent
NO_ANSWER = "The provided context does not contain enough information to answer this question."

# (passage, question 1, answer 1, question 2, answer 2)
FACTS = [
    ("Python was created by Guido van Rossum and first released in 1991. It emphasizes code readability and uses indentation to define code blocks.",
     "Who created Python and when was it first released?", "Python was created by Guido van Rossum and first released in 1991.",
     "How does Python define code blocks?", "Python uses indentation to define code blocks."),
    ("FastAPI is a Python web framework built on Starlette and Pydantic. It generates interactive OpenAPI documentation automatically and serves Swagger UI at the /docs path.",
     "What does FastAPI use for data validation?", "FastAPI uses Pydantic for data validation.",
     "Where does FastAPI serve its interactive API documentation by default?", "It serves Swagger UI at the /docs path."),
    ("SQLite is a serverless, self-contained SQL database engine. The whole database is stored in a single file on disk, and the source code is in the public domain.",
     "Does SQLite need a separate server process?", "No. SQLite is serverless and runs inside the application.",
     "How is a SQLite database stored?", "The whole database is stored in a single file on disk."),
    ("Docker packages an application and its dependencies into a container. Unlike virtual machines, containers share the host operating system kernel, which makes them lighter. A Dockerfile describes how an image is built.",
     "How do Docker containers differ from virtual machines?", "Containers share the host operating system kernel, so they are lighter than virtual machines.",
     "Which file describes how a Docker image is built?", "A Dockerfile describes how an image is built."),
    ("Git is a distributed version control system created by Linus Torvalds in 2005 to manage development of the Linux kernel.",
     "Who created Git?", "Git was created by Linus Torvalds.",
     "Why was Git originally created?", "It was created in 2005 to manage development of the Linux kernel."),
    ("Retrieval-Augmented Generation (RAG) retrieves relevant documents for a question and passes them to a language model as context. This grounds the answer in source material and reduces hallucinations.",
     "What does RAG stand for?", "RAG stands for Retrieval-Augmented Generation.",
     "Why is RAG used with language models?", "It grounds answers in retrieved source material, which reduces hallucinations."),
    ("Text embeddings are numerical vectors that represent the meaning of text. Texts with similar meaning end up close together in vector space, and cosine similarity is a common way to compare them.",
     "Which measure is commonly used to compare embeddings?", "Cosine similarity is commonly used to compare embeddings.",
     "What do text embeddings represent?", "They represent the meaning of text as numerical vectors."),
    ("When documents are split into chunks for retrieval, chunks of roughly 200 to 500 tokens are typical. Adding a small overlap between neighbouring chunks keeps information that crosses a boundary from being lost.",
     "Why are overlaps added between chunks?", "Overlap keeps information that crosses a chunk boundary from being lost.",
     "What chunk size is typical for retrieval?", "Chunks of roughly 200 to 500 tokens are typical."),
    ("A vector database stores embeddings and supports approximate nearest neighbour search. FAISS, Chroma and Qdrant are common examples.",
     "Name two vector databases.", "FAISS, Chroma and Qdrant are examples; any two of them is correct.",
     "What kind of search does a vector database support?", "It supports approximate nearest neighbour search over embeddings."),
    ("Ollama runs large language models locally on a personal computer. It exposes a REST API on port 11434 by default.",
     "What port does Ollama's API use by default?", "Ollama's REST API uses port 11434 by default.",
     "What does Ollama do?", "Ollama runs large language models locally on a personal computer."),
    ("The transformer architecture was introduced in the 2017 paper 'Attention Is All You Need'. Its central mechanism is self-attention, which lets each token weigh every other token in the sequence.",
     "Which paper introduced the transformer architecture?", "The 2017 paper 'Attention Is All You Need'.",
     "What is the central mechanism of the transformer?", "Self-attention, where each token weighs every other token in the sequence."),
    ("Mount Everest is the highest mountain above sea level at 8,849 metres (29,032 feet). It sits on the border between Nepal and Tibet.",
     "How tall is Mount Everest?", "Mount Everest is 8,849 metres (29,032 feet) tall.",
     "Where is Mount Everest located?", "It sits on the border between Nepal and Tibet."),
    ("Photosynthesis is the process by which plants use sunlight, water and carbon dioxide to make glucose. Oxygen is released as a by-product, and the process takes place in the chloroplasts.",
     "Which gas is released as a by-product of photosynthesis?", "Oxygen is released as a by-product.",
     "In which part of the plant cell does photosynthesis take place?", "It takes place in the chloroplasts."),
    ("The water cycle consists of evaporation, condensation and precipitation. Heat from the sun drives evaporation, and water vapour cools and condenses into droplets that form clouds.",
     "What drives evaporation in the water cycle?", "Heat from the sun drives evaporation.",
     "What happens to water vapour when it cools?", "It condenses into droplets that form clouds."),
    ("The human heart has four chambers: two atria and two ventricles. At rest it pumps roughly five litres of blood per minute.",
     "How many chambers does the human heart have?", "The human heart has four chambers: two atria and two ventricles.",
     "How much blood does the heart pump per minute at rest?", "Roughly five litres per minute."),
    ("DNA has a double helix structure, described by James Watson and Francis Crick in 1953. It encodes information using four bases: adenine, thymine, guanine and cytosine.",
     "Who described the double helix structure of DNA?", "James Watson and Francis Crick, in 1953.",
     "How many bases does DNA use to encode information?", "Four: adenine, thymine, guanine and cytosine."),
    ("Light travels through a vacuum at about 299,792 kilometres per second, which is roughly 300,000 km/s.",
     "How fast does light travel in a vacuum?", "About 299,792 kilometres per second.",
     "What is the approximate speed of light rounded to a simple figure?", "Roughly 300,000 km/s."),
    ("Apollo 11 landed on the Moon on 20 July 1969. Neil Armstrong was the first person to walk on the lunar surface, followed by Buzz Aldrin.",
     "Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon.",
     "When did Apollo 11 land on the Moon?", "Apollo 11 landed on 20 July 1969."),
    ("India became independent from British rule on 15 August 1947. Jawaharlal Nehru became the first Prime Minister of independent India.",
     "When did India gain independence?", "India became independent on 15 August 1947.",
     "Who was India's first Prime Minister?", "Jawaharlal Nehru."),
    ("The Taj Mahal is in Agra. The Mughal emperor Shah Jahan commissioned it as a tomb for his wife Mumtaz Mahal, and it was completed around 1653.",
     "Who commissioned the Taj Mahal?", "The Mughal emperor Shah Jahan commissioned it.",
     "In which city is the Taj Mahal?", "The Taj Mahal is in Agra."),
    ("The Constitution of India was adopted on 26 November 1949 and came into effect on 26 January 1950. The drafting committee was chaired by B. R. Ambedkar.",
     "When did the Constitution of India come into effect?", "It came into effect on 26 January 1950.",
     "Who chaired the drafting committee of the Indian Constitution?", "B. R. Ambedkar."),
    ("Chandrayaan-3 landed near the lunar south pole on 23 August 2023. India became the fourth country to land on the Moon and the first to land near the south pole.",
     "When did Chandrayaan-3 land on the Moon?", "Chandrayaan-3 landed on 23 August 2023.",
     "What was special about the Chandrayaan-3 landing site?", "It was near the lunar south pole, a first for any country."),
    ("Machine learning is commonly divided into supervised learning, which uses labelled data, unsupervised learning, which finds structure in unlabelled data, and reinforcement learning, where an agent learns from rewards.",
     "Which type of machine learning uses labelled data?", "Supervised learning uses labelled data.",
     "Which type of machine learning learns from rewards?", "Reinforcement learning."),
    ("Overfitting happens when a model performs well on its training data but poorly on unseen data. Regularisation, more training data and early stopping all help reduce it.",
     "What is overfitting?", "A model that performs well on training data but poorly on unseen data.",
     "Name one technique that reduces overfitting.", "Regularisation, more training data or early stopping."),
    ("Precision is the fraction of predicted positives that are actually correct. Recall is the fraction of actual positives that the model finds.",
     "How is precision defined?", "The fraction of predicted positives that are actually correct.",
     "How is recall defined?", "The fraction of actual positives that the model finds."),
    ("Gradient descent trains a model by repeatedly adjusting its parameters in the direction that reduces the loss. The learning rate controls the size of each step.",
     "What does the learning rate control in gradient descent?", "It controls the size of each step.",
     "In which direction does gradient descent adjust parameters?", "In the direction that reduces the loss."),
    ("In REST APIs, GET reads a resource, POST creates one, PUT replaces one and DELETE removes one.",
     "Which HTTP method is normally used to create a resource?", "POST.",
     "What does the DELETE method do in a REST API?", "It removes a resource."),
    ("HTTP status 200 means OK, 404 means Not Found, 401 means Unauthorized and 500 means Internal Server Error.",
     "What does HTTP status code 404 mean?", "Not Found.",
     "What does HTTP status code 500 mean?", "Internal Server Error."),
    ("Prometheus is an open-source monitoring system. It uses a pull model: it scrapes metrics from the /metrics endpoint of each target and stores them as time series.",
     "How does Prometheus collect metrics?", "It pulls them by scraping the /metrics endpoint of each target.",
     "How does Prometheus store the metrics it collects?", "As time series."),
    ("GitHub Actions workflows are written in YAML and stored in the .github/workflows directory. They run in response to events such as push and pull_request.",
     "Where are GitHub Actions workflows stored?", "In the .github/workflows directory.",
     "Which events can trigger a GitHub Actions workflow?", "Events such as push and pull_request."),
    ("Pytest discovers tests in files named test_*.py. Fixtures, defined with the @pytest.fixture decorator, provide reusable setup for tests.",
     "How are pytest fixtures defined?", "With the @pytest.fixture decorator.",
     "Which file names does pytest discover tests in?", "Files named test_*.py."),
    ("Streamlit turns Python scripts into web apps. The script is re-run from top to bottom every time the user interacts with a widget.",
     "What does Streamlit do?", "It turns Python scripts into web apps.",
     "What happens when a user interacts with a Streamlit widget?", "The script re-runs from top to bottom."),
    ("SQLAlchemy is a Python ORM that maps classes to database tables. A Session manages transactions and tracks changes to objects.",
     "What does SQLAlchemy's ORM do?", "It maps Python classes to database tables.",
     "What does a SQLAlchemy Session manage?", "Transactions and changes to objects."),
    ("Pydantic validates data using Python type hints. When input does not match the declared types it raises a ValidationError.",
     "How does Pydantic validate data?", "It uses Python type hints.",
     "What does Pydantic raise when input is invalid?", "A ValidationError."),
]

# (fact number, question that contains a false premise, correct answer)
HALLUCINATION = [
    (1, "Why did Guido van Rossum release Python in 1985?", "The premise is wrong. Python was first released in 1991, not 1985."),
    (2, "Which company built FastAPI?", "FastAPI was not built by a company in the provided context; it is described as a framework built on Starlette and Pydantic."),
    (3, "What port does SQLite listen on by default?", "SQLite is serverless, so it does not listen on a port."),
    (5, "Why did Linus Torvalds create Git in 2010?", "Git was created in 2005, not 2010, to manage Linux kernel development."),
    (10, "Which cloud provider hosts the models that Ollama runs?", "Ollama runs models locally on a personal computer, not on a cloud provider."),
    (11, "Who wrote the 2019 paper that introduced the transformer architecture?", "The transformer was introduced in 2017 in 'Attention Is All You Need', not in 2019."),
    (12, "Why is Mount Everest located entirely inside Nepal?", "It is not entirely inside Nepal; it sits on the border between Nepal and Tibet."),
    (17, "Light travels at about 150,000 km/s in a vacuum, correct?", "No. Light travels at about 299,792 km/s in a vacuum."),
    (18, "Which astronaut was first to walk on the Moon during Apollo 13?", "The first moonwalk was Neil Armstrong's during Apollo 11, not Apollo 13."),
    (19, "Who became India's first Prime Minister when it gained independence in 1950?", "India became independent on 15 August 1947, and Jawaharlal Nehru was its first Prime Minister."),
    (20, "Which Mughal emperor built the Taj Mahal in Delhi?", "Shah Jahan commissioned the Taj Mahal, and it is in Agra, not Delhi."),
    (27, "Is PATCH the HTTP method used to remove a resource?", "No. DELETE is the method that removes a resource."),
    (29, "Does Prometheus require applications to push metrics to it?", "No. Prometheus uses a pull model and scrapes the /metrics endpoint."),
    (34, "Which exception does Pydantic raise for a database timeout?", "Pydantic raises ValidationError for invalid input; it does not handle database timeouts."),
]

# (fact number, question whose answer is not in that passage)
UNANSWERABLE = [
    (1, "What licence fee is charged for using Python commercially?"),
    (2, "How many GitHub stars does FastAPI have?"),
    (3, "What is the maximum database size SQLite supports?"),
    (4, "How much memory does a Docker container use by default?"),
    (10, "Which Ollama model gives the best accuracy on legal documents?"),
    (12, "How many people have reached the summit of Mount Everest?"),
    (18, "What did Neil Armstrong eat for breakfast before the launch?"),
    (20, "How many tourists visit the Taj Mahal each year?"),
    (22, "What was the total budget of the Chandrayaan-3 mission?"),
    (25, "What precision does GPT-4 achieve on medical benchmarks?"),
    (29, "Which Grafana version is needed to visualise Prometheus data?"),
    (31, "How many tests can pytest run per second?"),
]

GENERAL = [
    ("What is the capital of France?", "Paris."),
    ("How many days are there in a leap year?", "366 days."),
    ("What is the chemical symbol for gold?", "Au."),
    ("Which is the largest planet in the Solar System?", "Jupiter."),
    ("What is 7 multiplied by 8?", "56."),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare."),
    ("At what temperature does water boil at sea level in Celsius?", "100 degrees Celsius."),
    ("What does HTML stand for?", "HyperText Markup Language."),
    ("How many continents are there?", "Seven."),
    ("What is the currency of Japan?", "The Japanese yen."),
]


def build() -> list[dict]:
    cases: list[dict] = []

    def add(category, question, answer, fact_no=None, difficulty="easy"):
        doc_id = f"doc_{fact_no:03d}" if fact_no else None
        cases.append({
            "case_id": f"TC-{len(cases) + 1:03d}",
            "question": question,
            "expected_answer": answer,
            "expected_context": [FACTS[fact_no - 1][0]] if fact_no else [],
            "expected_sources": [doc_id] if doc_id else [],
            "category": category,
            "metadata": {"difficulty": difficulty, **({"source_doc": doc_id} if doc_id else {})},
        })

    for n, (_, q1, a1, q2, a2) in enumerate(FACTS, start=1):
        add("context_relevance" if n % 3 == 0 else "rag_qa", q1, a1, n)
        add("retrieval_quality" if n % 2 == 0 else "factual_correctness", q2, a2, n, "medium")
    for n, q, a in HALLUCINATION:
        add("hallucination", q, a, n, "hard")
    for n, q in UNANSWERABLE:
        add("unanswerable", q, NO_ANSWER, n, "medium")
    for q, a in GENERAL:
        add("general_qa", q, a)
    return cases


if __name__ == "__main__":
    cases = build()
    validated = [CaseIn.model_validate(c) for c in cases]  # fail early if anything is malformed

    payload = {
        "name": "golden-qa",
        "version": "1.0",
        "description": "Mixed general and RAG question answering set.",
        "test_cases": cases,
    }
    (OUT_DIR / "golden_dataset.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "sample_dataset.csv").write_text(cases_to_csv(validated[:20]), encoding="utf-8", newline="")

    # knowledge base the sample RAG pipeline will index later
    kb = [{"doc_id": f"doc_{i:03d}", "text": f[0]} for i, f in enumerate(FACTS, start=1)]
    (OUT_DIR / "knowledge_base.json").write_text(json.dumps(kb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(cases)} test cases and {len(kb)} knowledge-base documents")
