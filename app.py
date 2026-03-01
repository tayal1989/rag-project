import os
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class LocalRAG:
    def __init__(self, file_path):
        self.file_path = file_path
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.llm = ChatOllama(model="llama3", temperature=0)
        self.vector_db = None
        self.chat_history = [] 

    def process_document(self):
        print(f"--- Loading: {self.file_path} ---")
        loader = TextLoader(self.file_path) if self.file_path.endswith(".txt") else PyPDFLoader(self.file_path)
        docs = loader.load()
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(docs)
        self.vector_db = Chroma.from_documents(
            documents=chunks, 
            embedding=self.embeddings, 
            persist_directory="./chroma_db"
        )
        print("--- Database Ready ---")

    def ask(self, user_input):
        retriever = self.vector_db.as_retriever()

        # 1. STANDALONE QUESTION GENERATOR
        # Converts "Who is he?" -> "Who is Vishal Agarwal?"
        condense_q_system_prompt = (
            "Given chat history and a follow-up question, rephrase the "
            "follow-up into a standalone question. Do NOT answer it."
        )
        condense_q_prompt = ChatPromptTemplate.from_messages([
            ("system", condense_q_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])
        
        # This small chain rephrases the question
        condense_chain = condense_q_prompt | self.llm | StrOutputParser()

        # 2. ANSWER GENERATOR
        qa_system_prompt = (
            "Answer the question based ONLY on the context: \n\n{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])

        # 3. LINKING IT ALL TOGETHER (LCEL)
        # First, we condense the question
        standalone_question = condense_chain.invoke({
            "chat_history": self.chat_history,
            "input": user_input
        })

        # Then, we retrieve context using that new question
        context_docs = retriever.invoke(standalone_question)
        context_text = "\n\n".join([doc.page_content for doc in context_docs])

        # Finally, we generate the answer
        full_chain = qa_prompt | self.llm | StrOutputParser()
        answer = full_chain.invoke({
            "context": context_text,
            "chat_history": self.chat_history,
            "input": user_input
        })

        # Update history
        self.chat_history.extend([
            HumanMessage(content=user_input),
            AIMessage(content=answer)
        ])
        
        return answer

if __name__ == "__main__":
    rag = LocalRAG("company_policy.txt")
    rag.process_document()
    
    while True:
        query = input("\nYou: ")
        if query.lower() == 'exit': break
        print(f"AI: {rag.ask(query)}")
