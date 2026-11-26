# 🤖 AI Customer Support

### Intelligent, Context-Aware Customer Support Powered by RAG, Pinecone & Groq

<p align="center">
  An AI-powered support assistant that retrieves information from a trusted knowledge base and generates context-grounded answers with source citations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Pinecone-000000?style=for-the-badge&logo=pinecone&logoColor=white" />
  <img src="https://img.shields.io/badge/Groq-LLM-orange?style=for-the-badge" />
</p>

<p align="center">
  <b>Retrieval-Augmented Generation • Semantic Search • LLM Integration • Hallucination Reduction</b>
</p>

---

## ✨ About the Project

AI Customer Support is a knowledge-base-driven chatbot designed to make customer support smarter, faster, and more reliable.

Unlike traditional chatbots that generate answers solely from an LLM's internal knowledge, this application uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information before generating a response.

The system searches a knowledge base using vector embeddings, retrieves relevant context through Pinecone, and uses a Groq-hosted language model to generate a helpful response.

**The goal:** Make AI responses more relevant, context-aware, and grounded in available information.

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🧠 RAG Pipeline | Generates answers grounded in retrieved knowledge |
| 🔎 Semantic Search | Finds information based on meaning, not just keywords |
| ⚡ Pinecone Vector DB | Efficient similarity-based information retrieval |
| 🤖 Groq LLM | Fast LLM-powered response generation |
| 💬 Conversational Memory | Understands follow-up questions using recent chat history |
| 📚 Source Citations | Displays references supporting generated answers |
| 🛡️ Hallucination Reduction | Uses relevance filtering and context-restricted prompts |
| 📊 Retrieval Evaluation | Evaluates retrieval relevance for different questions |
| 🌐 Streamlit UI | Simple and interactive chatbot experience |

---

## 🏗️ System Architecture

<p align="center">
  <img src="https://img.shields.io/badge/USER-QUESTION-2563EB?style=flat-square" />
  <br/>⬇️<br/>
  <img src="https://img.shields.io/badge/QUERY-REWRITING-7C3AED?style=flat-square" />
  <br/>⬇️<br/>
  <img src="https://img.shields.io/badge/EMBEDDING-GENERATION-0891B2?style=flat-square" />
  <br/>⬇️<br/>
  <img src="https://img.shields.io/badge/PINECONE-VECTOR-000000?style=flat-square" />
  <br/>⬇️<br/>
  <img src="https://img.shields.io/badge/CONTEXT-RETRIEVAL-059669?style=flat-square" />
  <br/>⬇️<br/>
  <img src="https://img.shields.io/badge/GROQ-LLM-EB6B25?style=flat-square" />
  <br/>⬇️<br/>
  <img src="https://img.shields.io/badge/ANSWER-+%20CITATIONS-16A34A?style=flat-square" />
</p>

### How It Works

1. **User Query:** The user asks a question through the Streamlit interface.
2. **Query Rewriting:** Follow-up questions are rewritten using recent conversation history.
3. **Embedding Generation:** The question is converted into a vector representation.
4. **Semantic Retrieval:** Pinecone searches for relevant knowledge-base chunks.
5. **Context Filtering:** Low-relevance results are filtered using a score threshold.
6. **Response Generation:** Groq generates an answer using the retrieved context.
7. **Citation Handling:** Source references are validated and included with the response.

---

## 🛠️ Tech Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,streamlit" />
</p>

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Chatbot interface |
| Pinecone | Vector database and semantic retrieval |
| multilingual-e5-large | Text embedding model |
| Groq API | LLM inference |
| Prompt Engineering | Context-grounded answer generation |

---

## 📂 Project Structure

```text
AI_CUSTOMER_SUPPORT/
│
├── rag/
│   ├── chunker.py          # Document chunking
│   ├── embeddings.py       # Embedding generation
│   ├── retriever.py        # Semantic retrieval
│   └── generator.py        # LLM response generation
│
├── ingest.py               # Knowledge-base ingestion
├── eval_retrieval.py       # Retrieval evaluation
├── app.py                  # Streamlit application
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Rudranil2004-Das/AI_CUSTOMER_SUPPORT.git

cd AI_CUSTOMER_SUPPORT
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows:**
```powershell
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Keys

Create a `.env` file in the root directory:

```env
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key
```

> 🔐 Keep your API keys private. Never upload your `.env` file to GitHub.

### 5. Ingest Knowledge Base

```bash
python ingest.py
```

### 6. Launch the Application

```bash
streamlit run app.py
```

---

## 🛡️ Making AI Responses More Reliable

One of the main design goals of this project is to reduce unsupported AI-generated answers.

The application incorporates:

- **Relevance Thresholding:** Filters weak retrieval matches.
- **Grounded Prompting:** Instructs the LLM to use retrieved context.
- **Fallback Responses:** Avoids generating an answer when relevant context is unavailable.
- **Low-Temperature Generation:** Encourages more consistent responses.
- **Citation Validation:** Checks source references in generated answers.
- **Conversation Context:** Rewrites follow-up questions using recent messages.

*These techniques reduce hallucination risk but cannot guarantee completely error-free answers.*

---

## 📈 Retrieval Evaluation

The project includes a retrieval evaluation script to inspect how effectively the system finds relevant knowledge-base content.

```bash
python eval_retrieval.py
```

This helps examine retrieval behavior for both relevant and out-of-scope questions.

---

## 🔮 Future Enhancements

- [ ] FastAPI backend and REST API integration
- [ ] Automated RAG evaluation metrics
- [ ] Docker-based deployment
- [ ] Multiple knowledge-base support
- [ ] User authentication and chat history
- [ ] Advanced monitoring and observability

---

## 💡 Key Learning Outcomes

Building this project helped me explore practical applications of:

- Retrieval-Augmented Generation (RAG)
- Vector embeddings and semantic search
- Pinecone vector database integration
- LLM API integration and prompt engineering
- Conversational query rewriting
- Context management and citation handling
- Retrieval evaluation and hallucination reduction

---

## 👨‍💻 Author

<p align="center">
  <b>Rudranil Das</b>
  <br/>
  Python Developer | AI & Machine Learning Enthusiast
  <br/><br/>
  <a href="https://github.com/Rudranil2004-Das">GitHub</a> •
  <a href="https://www.linkedin.com/in/rudranil-das-34783725b">LinkedIn</a> •
  <a href="https://portfolio-jhlp.vercel.app/">Portfolio</a>
</p>

---

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star!
  <br/><br/>
  <b>Built with Python, RAG, and a passion for practical AI.</b>
</p>
