import os
import pandas as pd
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

# ✅ Step 1: Set your API key
os.environ["OPENAI_API_KEY"] = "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"  # Replace with your real key

# ✅ Step 2: Load CSV file
df = pd.read_csv("tollywood_heroes.csv")
#print("📄 Data loaded successfully:\n")
#print(df.head())

# ✅ Step 3: Convert DataFrame to plain text
text_data = df.to_string(index=False)

# ✅ Step 4: Split into chunks
docs = [Document(page_content=text_data)]
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
chunks = splitter.split_documents(docs)

# ✅ Step 5: Embed the data and build a vector store
vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())

# ✅ Step 6: Create the chatbot using ChatOpenAI (gpt-3.5-turbo)
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model_name="gpt-3.5-turbo"),
    retriever=vectorstore.as_retriever()
)

# ✅ Step 7: Chat loop
print("\n🤖 Tollywood Chatbot is ready! Ask me anything about the heroes.\nType 'exit' to quit.\n")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        print("👋 Goodbye!")
        break
    answer = qa_chain.invoke({"query": query})  # use `.invoke()` for latest versions
    print("Bot:", answer['result'])
