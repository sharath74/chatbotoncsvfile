import streamlit as st
import pandas as pd
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
import os

# ✅ Set OpenAI API key (make sure it's valid)
os.environ["OPENAI_API_KEY"] = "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"  # Replace with your actual key

# ✅ Load CSV
csv_path = "C:/Users/sharu/OneDrive/Desktop/chatbot/tollywood_heroes.csv"
df = pd.read_csv(csv_path)

# ✅ Convert to plain text and split
text_data = df.to_string(index=False)
docs = [Document(page_content=text_data)]
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
chunks = splitter.split_documents(docs)

# ✅ Embed and create vector store
vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())

# ✅ Setup LLM QA
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model_name="gpt-3.5-turbo"),
    retriever=vectorstore.as_retriever()
)

# ✅ Streamlit UI
st.set_page_config(page_title="🎬 TFI Chatbot", layout="centered")
st.title("🎬 Tollywood Heroes Chatbot")
st.markdown("Ask about any Telugu actor! 💬 Powered by GPT-3.5 + CSV + FAISS.")

query = st.text_input("🔍 Ask a question about Tollywood...", placeholder="e.g., Who is Mahesh Babu?")

if query:
    with st.spinner("Thinking... 💭"):
        try:
            answer = qa_chain.invoke({"query": query})
            st.success("🎤 Answer:")
            st.markdown(answer['result'])
        except Exception as e:
            st.error(f"❌ Error: {e}")

# Optional: Show raw data
with st.expander("📄 Show CSV Data"):
    st.dataframe(df)
