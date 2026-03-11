import os 
import faiss, pickle # Used in P1
import ollama, numpy as np # Used in P2

vector_index_file = "str2vector.index"
pickle_file = "chunks.pkl"

if not os.path.exists(vector_index_file) or not os.path.exists(pickle_file):
    print("Pre-requisites not found. Run 'pdf2vectorDB.py' before running this file.")
    exit()

## P1: Unpack the vector index file using faiss and load the pickle data from the 'pdf2vectorDB.py' output
index = faiss.read_index(vector_index_file)
with open(pickle_file, 'rb') as file:
    pickle_data = pickle.load(file)

chunks = pickle_data['chunks']
metadata = pickle_data['metadata']
tot_pages = pickle_data['total_pages']

ai_role = input("Be specific to the document, who do you want the AI to be? (Lawyer, Engineer, etc.) Press Enter to skip: ")
if ai_role == '': ai_role = 'General'

chat_history = [
    {'role': "system", 'content': f"You're a {ai_role} in a renowned company. You are answering questions about a {tot_pages}-page document. When providing answers, mention page numbers when relevant."},
]

def process_query(user_query, history):
    try:
        ## P2: Convert the user's query (string) to a vector to find the nearest matches
        response = ollama.embeddings(
            model='nomic-embed-text-v2-moe',
            prompt=user_query,
        )

        query_vector = np.array(response['embedding']).reshape(1,-1)
    
        scores, indices = index.search(query_vector.astype('float32'), 3)

        context_parts = []
        for idx in indices[0]:
            chunk_text = chunks[idx]
            page_num = metadata[idx]['estimated_page']
            context_parts.append(f"[Page {page_num}]: {chunk_text}")

        full_context = '\n\n'.join(context_parts)

        history.append({
            'role': 'user', 
            'content': f"Context: {full_context}\n\nQuestion: {user_query}\n\nAnswer based on the context:"
        })

        response_llama = ollama.chat(
            model = 'llama3.2',
            messages = history,
        )
        
        llama_answer = response_llama.message.content
        print(f"\nAssistant:\n{llama_answer}\n")
    
        history.append({
            'role': 'assistant',
            'content': llama_answer
        })

    except Exception as e:
        print(f"Error processing question: {str(e)}")

while True:
    prompt = input("Ask a question? (Type 'q' to exit): ")
    if prompt.lower() in ['q', 'exit', 'bye']:
        print("Thanks, exiting now. Goodbye!")
        break
    
    if prompt.strip():
        process_query(prompt, chat_history)

    if prompt == '':
        print("Enter a valid query on the document.")