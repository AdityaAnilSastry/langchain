# LangChain

Hands-on experiments with **LangChain** chat models, text embeddings, chains, document loaders, output parsers, and text splitters, covering cloud APIs (Google Gemini, Hugging Face Inference), local Hugging Face inference (`TinyLlama`), and semantic document processing.

## Project Structure

```text
├── Chains/
│   └── parallelChain.py
├── ChatModels/
├── DocumentLoaders/
│   └── data/
├── EmbeddedModels/
├── OutputParsers/
├── TextSplitter/
├── prompt/
├── .gitignore
├── README.md
└── requirements.txt
```

## Features Covered

* **Cloud Chat Models:** Invoking `ChatGoogleGenerativeAI` (Gemini 3.5 Flash Lite) and `HuggingFaceEndpoint` (`meta-llama/Llama-3.1-8B-Instruct`) with environment variables managed through `python-dotenv`.
* **Local Chat Inference:** Running `TinyLlama/TinyLlama-1.1B-Chat-v1.0` locally via `HuggingFacePipeline` and `transformers`.
* **Local Text Embeddings:** Generating 384-dimensional dense vectors using `sentence-transformers/all-MiniLM-L6-v2`, including single and batch embedding generation.
* **Semantic Similarity Search:** Ranking candidate documents against a user query using `scikit-learn` cosine similarity and NumPy (`np.argmax`).
* **Chat History Management:** Maintaining conversational history using Python lists and LangChain's built-in message classes (`SystemMessage`, `HumanMessage`, `AIMessage`).
* **Prompt Templates:** Using `ChatPromptTemplate` and `MessagesPlaceholder` to dynamically insert conversation history and user queries into structured chat prompts.
* **Parallel Chains:** Executing multiple chains simultaneously using `RunnableParallel` to generate outputs from different prompts and combining their results.
* **Document Loaders:** Loading documents from different sources using `TextLoader`, `PyPDFLoader`, `WebBaseLoader`, and `DirectoryLoader`.
* **Output Parsers:** Formatting and parsing LLM responses using `StrOutputParser` and `JsonOutputParser`, including chaining parsers with models.
* **Text Splitting:** Splitting documents into manageable chunks using `RecursiveCharacterTextSplitter` and semantic splitting with Hugging Face embeddings.

## Setup & Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/<your-username>/langchain.git
   cd langchain
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python -m venv venv
   ```

   **Windows (PowerShell):**
   ```bash
   .\venv\Scripts\Activate.ps1
   ```

   **macOS/Linux:**
   ```bash
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   python -m pip install -r requirements.txt
   ```

4. **Configure environment variables:**

   Create a `.env` file in the root directory and add the required API keys:

   ```env
   GOOGLE_API_KEY=your_google_api_key
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
   ```

## Usage

The repository contains independent Python scripts demonstrating different LangChain concepts. Activate the virtual environment, install the dependencies, and run the relevant scripts from the project root to explore each implementation.
