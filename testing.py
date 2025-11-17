from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import httpx
import os
import urllib3
import numpy as np

# --- Setup cache directory ---
tiktoken_cache_dir = "./tiktoken_cache"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# --- Disable SSL verification (temporary) ---
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
client = httpx.Client(verify=False, timeout=None)

# --- Initialize LLM and Embeddings ---
llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-gpt-4o-mini",
    api_key="sk-qyjqVozaHTcgKHBFf9BgNg",
    http_client=client
)

"""

embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    api_key="sk-4b1YF6_RySVLgpwZdE9NSw",
    http_client=client
)
"""

# --- Test LLM ---
print(llm.invoke("Tell me about yourself").content)

# --- Test Embeddings + Similarity ---
text1 = "LangChain helps build applications with LLMs."
text2 = "LangChain is a framework for developing language model applications."

embedding1 = embedding_model.embed_query(text1)
embedding2 = embedding_model.embed_query(text2)

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

similarity = cosine_similarity(embedding1, embedding2)
print(f"Cosine Similarity: {similarity:.4f}")
