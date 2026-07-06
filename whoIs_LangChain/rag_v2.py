from langchain_community.llms import Ollama
from langchain_community.document_loaders import TextLoader

llm = Ollama(model="mistral")

loader = TextLoader("about_me.txt")