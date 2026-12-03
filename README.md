# Web Design FAQ Chatbot

A beginner-friendly FAQ chatbot that answers common web design questions. It preprocesses user input, converts FAQ questions into TF-IDF vectors, and uses cosine similarity to select the closest matching question. A Gradio interface provides a simple browser-based chat experience.

## Features

- Answers questions about responsive design, UX/UI, SEO, CMS platforms, accessibility, and web design tools.
- Text preprocessing with lowercasing, tokenization, punctuation removal, and stop-word filtering.
- TF-IDF vectorization and cosine similarity for FAQ matching.
- Similarity threshold to avoid returning unrelated answers.
- Interactive Gradio web interface with example questions.

## Requirements

- Python 3.9 or newer
- Packages listed in `requirements.txt`

## Run locally

1. Clone the repository:

   ```bash
   git clone https://github.com/umershahid8901-sup/faq-chatbot.git
   cd faq-chatbot
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS/Linux
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start the chatbot:

   ```bash
   python faq_chatbot.py
   ```

5. Open the local Gradio URL printed in the terminal.

## How it works

1. The chatbot preprocesses the user's question.
2. It transforms the question into a TF-IDF vector using the same vocabulary as the FAQ questions.
3. Cosine similarity scores the input against the stored FAQ questions.
4. The chatbot returns the answer for the closest question when its score meets the configured threshold; otherwise, it asks the user to rephrase.

## Project structure

```text
faq-chatbot/
├── faq_chatbot.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

This is a small retrieval-based educational chatbot, not a generative AI assistant. It can only answer questions covered by its built-in FAQ data, and similarity matching may occasionally select an imperfect match. Add more question-and-answer pairs to `FAQ_DATA` to expand its knowledge.

## License

No license file was included in the supplied project archive. Add a license only if you have the rights and want to specify reuse terms.
