"""Web Design FAQ chatbot using TF-IDF and cosine similarity."""

from __future__ import annotations

import re
from typing import Dict, List

import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQ_DATA: Dict[str, str] = {
    "What is web design?": "Web design is the process of creating visually appealing and user-friendly websites.",
    "What is responsive design?": "Responsive design ensures that a website works well on all devices, including mobiles and tablets.",
    "What are UX and UI?": "UX means user experience and UI means user interface. Both focus on how people interact with a website or application.",
    "What tools do web designers use?": "Popular tools include Figma, Adobe XD, Sketch, and code editors such as Visual Studio Code.",
    "Do I need to know coding to be a web designer?": "Coding is not always required, but HTML, CSS, and JavaScript knowledge is beneficial.",
    "What is SEO in web design?": "SEO (Search Engine Optimization) helps improve a website's visibility in search engine results.",
    "How long does it take to design a website?": "It depends on the project's complexity. A simple website may take days, while a larger project can take weeks or longer.",
    "What is a CMS?": "A Content Management System (CMS) lets you create and manage website content. WordPress and Joomla are examples.",
    "What is accessibility in web design?": "Accessibility means designing websites so people with disabilities can use and navigate them.",
    "What is mobile-first design?": "Mobile-first design means designing for smaller mobile screens first, then adapting the layout for larger screens.",
}


def preprocess(text: str) -> str:
    """Lowercase text and remove punctuation and common English stop words."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "do",
        "for", "from", "how", "i", "in", "is", "it", "me", "of", "on",
        "or", "the", "to", "what", "when", "where", "which", "who", "why",
        "with", "you", "your",
    }
    return " ".join(word for word in tokens if word not in stop_words)


QUESTIONS: List[str] = list(FAQ_DATA.keys())
PROCESSED_QUESTIONS = [preprocess(question) for question in QUESTIONS]
VECTORIZER = TfidfVectorizer()
FAQ_MATRIX = VECTORIZER.fit_transform(PROCESSED_QUESTIONS)


def chatbot_response(user_input: str) -> str:
    """Return the closest FAQ answer when similarity is high enough."""
    if not user_input or not user_input.strip():
        return "Please enter a question about web design."

    processed_input = preprocess(user_input)
    if not processed_input:
        return "Please enter a little more detail so I can find a matching FAQ."

    user_vector = VECTORIZER.transform([processed_input])
    scores = cosine_similarity(user_vector, FAQ_MATRIX)[0]
    best_index = int(scores.argmax())
    best_score = float(scores[best_index])

    if best_score >= 0.25:
        matched_question = QUESTIONS[best_index]
        return (
            f"**Matched FAQ:** {matched_question}\n\n"
            f"{FAQ_DATA[matched_question]}\n\n"
            f"*Match score: {best_score:.2f}*"
        )

    return (
        "I couldn't find a close match. Try asking about responsive design, "
        "UX/UI, SEO, CMS, accessibility, or other web design topics."
    )


def main() -> None:
    demo = gr.Interface(
        fn=chatbot_response,
        inputs=gr.Textbox(
            lines=2,
            placeholder="Ask a web design question...",
            label="Your question",
        ),
        outputs=gr.Markdown(label="Chatbot response"),
        title="Web Design FAQ Chatbot",
        description=(
            "Ask questions about web design, responsive layouts, UX/UI, SEO, "
            "tools, and more. Answers are selected using TF-IDF and cosine similarity."
        ),
        examples=[
            "What is responsive design?",
            "Which tools do web designers use?",
            "What does SEO mean?",
        ],
    )
    demo.launch()


if __name__ == "__main__":
    main()
