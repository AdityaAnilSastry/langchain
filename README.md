
# LangChain

Hands-on experiments with **LangChain** chat models and text embeddings, covering cloud APIs (Google Gemini, Hugging Face Inference), local Hugging Face inference (`TinyLlama`), and semantic document similarity search.

## Project Structure

```text
├── ChatModels/
│   ├── google.py                # Chat inference using Google Gemini API
│   ├── huggingface.py           # Serverless inference via HuggingFaceEndpoint (Llama-3.1)
│   ├── HFLocal.py               # Local offline inference via HuggingFacePipeline (TinyLlama)
│   └── notes.md                 # Setup and troubleshooting notes
├── EmbeddedModels/
│   ├── HFLocalEmbed.py          # Single & batch sentence embeddings (all-MiniLM-L6-v2)
│   └── document_similarity.py   # Cosine similarity semantic search over documents
├── prompt/
│   ├── chat.txt                 # Sample conversation history
│   ├── chatbot.py               # Chatbot with manually maintained chat history
│   ├── chatbot2.py              # Chatbot using LangChain message classes
│   └── messages.py              # ChatPromptTemplate and MessagesPlaceholder
├── .gitignore
└── requirements.txt
```

## Features Covered
* **Cloud Chat Models:** Invoking `ChatGoogleGenerativeAI` and `HuggingFaceEndpoint` (`meta-llama/Llama-3.1-8B-Instruct`) with environment variables managed via `python-dotenv`.
* **Local Chat Inference:** Running `TinyLlama/TinyLlama-1.1B-Chat-v1.0` locally via `HuggingFacePipeline` and `transformers`.
* **Local Text Embeddings:** Generating 384-dimensional dense vectors using `sentence-transformers/all-MiniLM-L6-v2`.
* **Semantic Similarity Search:** Ranking candidate documents against a user query using `scikit-learn` cosine similarity and NumPy (`np.argmax`).
* **Chat History Management:** Maintaining conversational history using Python lists and LangChain's built-in message classes (`SystemMessage`, `HumanMessage`, `AIMessage`).
* **Prompt Templates:** Using `ChatPromptTemplate` and `MessagesPlaceholder` to dynamically insert conversation history and user queries into structured chat prompts.

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/langchain-models-playground.git
   cd langchain-models-playground
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the root directory and add your API keys:
   ```env
   GOOGLE_API_KEY=your_google_api_key
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
   ```

## Usage

Run any script from the project root:

```bash
python ChatModels/google.py
python ChatModels/HFLocal.py
python EmbeddedModels/document_similarity.py
python prompt/chatbot.py
python prompt/chatbot2.py
python prompt/messages.py
```
