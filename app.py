import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Integration Mini-Lab Chatbot", page_icon="🤖")

documents = [
    {
        "title": "AGILE Development",
        "content": """
        Agile is a software development approach based on iterative progress, collaboration, and flexibility.
        Instead of building everything at once, Agile teams work in short cycles called sprints.
        Common Agile practices include sprint planning, daily stand-up meetings, backlog refinement, reviews, and retrospectives.
        Agile helps teams respond quickly to changing requirements and improve products continuously.
        """
    },
    {
        "title": "Scrum Framework",
        "content": """
        Scrum is a popular Agile framework used to manage software projects.
        Scrum teams often include a Product Owner, Scrum Master, and Developers.
        Work is organized in a product backlog, and tasks are completed during sprints.
        Scrum encourages teamwork, accountability, and frequent delivery of working software.
        """
    },
    {
        "title": "Open-Source Software",
        "content": """
        Open-source software is software whose source code is publicly available for anyone to inspect, modify, and distribute.
        Advantages of open-source software include transparency, community collaboration, lower cost, and faster innovation.
        Challenges include inconsistent documentation, security risks if poorly maintained, and difficulty coordinating large contributor communities.
        """
    },
    {
        "title": "Version Control",
        "content": """
        Version control systems like Git help developers track changes in code over time.
        They support collaboration by allowing multiple contributors to work on the same project.
        GitHub is a popular platform for hosting repositories, managing pull requests, and reviewing code.
        Version control is especially important in Agile and open-source development because it improves teamwork and project organization.
        """
    },
    {
        "title": "Responsible AI",
        "content": """
        Responsible AI means developing and using artificial intelligence in a fair, transparent, and safe way.
        AI systems can reflect bias from their training data and may generate incorrect or misleading responses.
        Developers should monitor outputs, communicate limitations clearly, and avoid over-relying on AI without human review.
        Ethical AI use includes fairness, accountability, privacy, and transparency.
        """
    }
]

doc_texts = [doc["content"] for doc in documents]
vectorizer = TfidfVectorizer(stop_words="english")
doc_vectors = vectorizer.fit_transform(doc_texts)

def retrieve_relevant_docs(question, top_k=2):
    question_vector = vectorizer.transform([question])
    similarities = cosine_similarity(question_vector, doc_vectors).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]
    return [documents[i] for i in top_indices]

def generate_answer(question, relevant_docs):
    q = question.lower()

    if "agile" in q:
        return "Agile is a software development approach based on iterative progress, collaboration, flexibility, and short sprints."
    elif "scrum" in q:
        return "Scrum is an Agile framework that organizes work using roles like Product Owner, Scrum Master, and Developers, usually through sprints and a product backlog."
    elif "open-source" in q or "open source" in q:
        return "Open-source software allows people to inspect, modify, and distribute source code. Its advantages include transparency, collaboration, lower cost, and faster innovation. Challenges include documentation issues, maintenance problems, and security risks."
    elif "version control" in q or "git" in q or "github" in q:
        return "Version control helps developers track code changes, collaborate with others, and manage software projects more effectively."
    elif "ethical" in q or "responsible ai" in q or "bias" in q:
        return "Responsible AI involves fairness, transparency, privacy, accountability, and awareness that AI can produce biased or inaccurate results."
    else:
        combined_titles = ", ".join(doc["title"] for doc in relevant_docs)
        return f"The chatbot found relevant information in: {combined_titles}. Based on those documents, it could not generate a more specific answer for that question."

st.title("🤖 AI Integration Mini-Lab Chatbot")
st.subheader("Software Development, AGILE, and Open-Source Q&A")

st.write("Ask a question about AGILE, Scrum, open-source software, version control, or responsible AI.")

with st.expander("Example questions"):
    st.write("- What is Agile?")
    st.write("- What are the advantages of open-source software?")
    st.write("- What does Scrum use to organize work?")
    st.write("- Why is Git important?")
    st.write("- What are some ethical concerns with AI?")

question = st.text_input("Enter your question:")

if question:
    relevant_docs = retrieve_relevant_docs(question)
    answer = generate_answer(question, relevant_docs)

    st.markdown("### Answer")
    st.write(answer)

    st.markdown("### Retrieved Sources")
    for doc in relevant_docs:
        st.write(f"- {doc['title']}")

    with st.expander("Show retrieved context"):
        for doc in relevant_docs:
            st.markdown(f"**{doc['title']}**")
            st.write(doc["content"])

st.markdown("---")
st.caption("Built with Streamlit and a simple retrieval-based chatbot design.")