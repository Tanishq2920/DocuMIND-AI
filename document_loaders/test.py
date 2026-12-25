from langchain_community.document_loaders import TextLoader

data =TextLoader("avengers.txt")
docs = data.load()
# print(docs[0].page_content)
print(len(docs))